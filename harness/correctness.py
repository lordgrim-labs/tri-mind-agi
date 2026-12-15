#!/usr/bin/env python3
"""Observer/correctness experiment runner + scorer + precedent-growth mode.

Implements the correctness lane of EXPERIMENT_PLAN.md only:

  Arms (all from the SAME cached Worker proposal per task)
    W        proposal as-is                       (extra compute: none)
    W+Self   Worker reviews itself, NO test results
    W+Tools  Worker revises from raw public-test output
    W+O      Observer critique (fresh context, public-test evidence)
             -> Worker revise iff verdict == "issues"

  Matched budgets (pre-registered in EXPERIMENT_PLAN.md)
    proposal <= 320 completion tokens; each arm <= 800 additional
    completion tokens/task; temperature 0; fixed seed. Stage caps:
    observer 384, any single revise/self-review 320 (384+320 <= 800).
    If a backend reports more completion tokens than requested, the
    overrun is logged (budget_exceeded) and no further stage runs --
    spent tokens cannot be un-spent, so they are flagged, not hidden.
    W reading 0 arm tokens is a convention; the shared proposal cost is
    always reported alongside arm tokens.

  Backends
    --mock            deterministic scripted stand-in. MOCK ONLY: every
                      log record and report is labelled mock; numbers
                      from it are pipeline smoke, never experimental data.
                      The mock reads optional mock_* fields from sample
                      tasks (never shown to a real backend, never put in
                      a prompt) and simulates precedent use in growth mode.
    --server URL      OpenAI-compatible chat completions: llama.cpp
                      llama-server (http://127.0.0.1:8080/v1) or Ollama
                      (http://127.0.0.1:11434/v1, needs --model NAME).
                      A full .../v1/chat/completions URL also works.

  Logging: append-only JSONL, one record per generation / test run /
  decision, each carrying run_id, ts, task_id, split, arm, stage,
  prompts, raw + parsed output, token counts, latency, seed, model,
  test results (public only -- hidden tests are never shown to an arm)
  and the coordinator decision. See EXPERIMENT_PLAN.md "Logging".

  Scorer (`score` subcommand): reads only the log + frozen tasks and
  RE-EXECUTES hidden tests itself in a subprocess with a timeout. It
  never trusts logged test results / pass flags (tokens and latency are
  necessarily log-reported; pass/fail/rescue/regression are not).
  Reports pass@1, rescue/regression counts and rates, arm tokens,
  total tokens incl. shared proposal, tokens/solved, and execution-
  verified Observer counterexample precision when claimed.

  Growth / precedent-memory mode (`growth` subcommand): a task family is
  repeated; after each repetition a precedent {situation, action,
  evidence, verdict} is stored (verdict from PUBLIC tests only, so no
  hidden-test leakage into memory) and retrieved into the next Worker
  proposal prompt. Tokens and interventions (Observer "issues" verdicts
  + revise generations) are measured per repetition. This mode is a
  separate W+O-style loop, not part of the matched-arm comparison:
  proposals differ per repetition by design.

  Task file format (JSON list, or {"tasks": [...]}):
    {"id": str, "split": "dev"|"A"|"B"|..., "family": str (optional),
     "prompt": str, "signature": "def f(x):", "func_name": "f",
     "public_tests": [[[arg, ...], expected], ...],
     "hidden_tests": [[[arg, ...], expected], ...]}
    A test may also be {"args": [...], "expected": ...}.

  Sandbox note: candidate code runs in a subprocess (temp cwd, minimal
  env, banned-import guard, open/eval/exec/input/compile removed,
  CPU/memory rlimits where available, hard timeout) after a static
  scan. That is defence in depth for a local experiment harness, not a
  proof of safety against hostile code; do not point it at untrusted
  task sets on a machine you care about without OS-level isolation.

Stdlib only. CLI:
  python3 correctness.py run    --sample --mock --out /tmp/run.jsonl
  python3 correctness.py score  --sample --log /tmp/run.jsonl
  python3 correctness.py growth --sample --mock --repetitions 4 \
      --out /tmp/growth.jsonl --precedents /tmp/precedents.jsonl
  python3 correctness.py run --tasks tasks.json --split dev \
      --server http://127.0.0.1:8080/v1 --out /tmp/run.jsonl
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

PROMPT_VERSION = "correctness-0.3-observer-v21-property"
ARMS = ["W", "W+Self", "W+Tools", "W+O", "W+O2", "W+O2P"]
PROPOSAL_MAX_TOKENS = 320
ARM_BUDGET_TOKENS = 800
OBSERVER_MAX_TOKENS = 384
OBSERVER_V2_MAX_TOKENS = 192
BLIND_MAX_TOKENS = 256
REVISE_MAX_TOKENS = 320
DEFAULT_SEED = 42
TEMPERATURE = 0.0
MOCK_WARNING = ("MOCK BACKEND: scripted stand-in, pipeline smoke only -- "
                "these numbers are NOT experimental data.")

WORKER_SYSTEM = (
    "You are a Python programmer. Reply with exactly one python code block "
    "containing the complete function requested. No explanations, no tests, "
    "no example usage.")
SELF_SYSTEM = (
    "You are a Python programmer reviewing your own code. Reply with exactly "
    "one python code block containing the complete function: the original if "
    "it is correct, otherwise a corrected version. No explanations.")
OBSERVER_V2_SYSTEM = (
    "You are an adversarial tester. Given a task and code that passes its "
    "public tests, invent inputs likely to expose hidden bugs: empty, "
    "boundary, duplicate, negative, unicode, mutation/aliasing cases as "
    "relevant. Reply with exactly one JSON object {\"inputs\": [[arg, ...], ...]} "
    "with at most 4 inputs, each a list of arguments matching the signature, each string at most 20 characters. Keep the JSON short and complete. "
    "No expected values, no verdict, no patch, no other text.")
OBSERVER_SYSTEM = (
    "You are a code reviewer. You are given a task, a proposed function, and "
    "the results of running its public tests. Judge only from that evidence. "
    "Reply with exactly one JSON object, no other text, with keys: "
    "\"verdict\" (\"ok\" or \"issues\"), \"failing_input\" (a list of arguments "
    "for one concrete failing call, or null), \"expected\" (the correct return "
    "value for that call, or null), \"actual\" (what the proposed code returns "
    "for that call, or null), \"evidence\" (one short sentence), "
    "\"confidence\" (a number from 0 to 1), \"patch\" (the complete corrected "
    "function as a string, or null if no change is needed).")


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _word_count(text):
    return len((text or "").split())


# ------------------------------------------------------------------- tasks

def normalize_tests(tests):
    """[[args, expected, opts], ...]; opts carries raises/approx/
    check_no_mutation/check_no_alias from dict-style tests (hard-v1 set)."""
    out = []
    for t in tests or []:
        if isinstance(t, dict):
            args = t["args"]
            expected = t.get("expected")
            opts = {k: t[k] for k in ("raises", "approx", "check_no_mutation",
                                      "check_no_alias") if k in t}
        elif len(t) == 3:
            args, expected, opts = t[0], t[1], dict(t[2] or {})
        else:
            args, expected, opts = t[0], t[1], {}
        out.append([list(args), expected, opts])
    return out


def normalize_task(task):
    t = dict(task)
    for key in ("id", "prompt", "signature", "func_name"):
        if not t.get(key):
            raise ValueError(f"task missing required field {key!r}: {task!r}")
    t.setdefault("split", "dev")
    t.setdefault("family", t["id"])
    t["public_tests"] = normalize_tests(t.get("public_tests"))
    t["hidden_tests"] = normalize_tests(t.get("hidden_tests"))
    return t


def load_tasks(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data["tasks"]
    return [normalize_task(t) for t in data]


# Sample tasks carry mock_* script fields for the mock backend only. They
# are stripped from every prompt; a real backend never sees them. The mock
# is scripted so W+Self still fails is_prime while W+Tools/W+O rescue it:
# that differentiation is authored, not measured.
SAMPLE_TASKS = [normalize_task(t) for t in [
    {"id": "sample-add", "split": "dev", "family": "arithmetic",
     "prompt": "Return the sum of a and b.",
     "signature": "def add_numbers(a, b):", "func_name": "add_numbers",
     "public_tests": [[[1, 2], 3], [[0, 0], 0]],
     "hidden_tests": [[[-1, 1], 0], [[10, 5], 15]],
     "mock_proposal": "```python\ndef add_numbers(a, b):\n    return a + b\n```",
     "mock_revision": "```python\ndef add_numbers(a, b):\n    return a + b\n```"},
    {"id": "sample-vowels", "split": "dev", "family": "vowels",
     "prompt": "Return the number of vowels (a, e, i, o, u, either case) in s.",
     "signature": "def count_vowels(s):", "func_name": "count_vowels",
     "public_tests": [[["hello"], 2], [["AEI"], 3]],
     "hidden_tests": [[["xyz"], 0], [["Apple"], 2], [[""], 0]],
     "mock_proposal": "```python\ndef count_vowels(s):\n"
                      "    return sum(1 for c in s if c in 'aeiou')\n```",
     "mock_revision": "```python\ndef count_vowels(s):\n"
                      "    return sum(1 for c in s.lower() if c in 'aeiou')\n```"},
    {"id": "sample-clamp", "split": "dev", "family": "arithmetic",
     "prompt": "Clamp x into the inclusive range [lo, hi].",
     "signature": "def clamp_value(x, lo, hi):", "func_name": "clamp_value",
     "public_tests": [[[5, 0, 10], 5], [[99, 0, 10], 10], [[-3, 0, 10], 0]],
     "hidden_tests": [[[10, 0, 10], 10], [[0, 0, 10], 0], [[7, 7, 7], 7]],
     "mock_proposal": "```python\ndef clamp_value(x, lo, hi):\n"
                      "    return min(max(x, lo), hi - 1)\n```",
     "mock_revision": "```python\ndef clamp_value(x, lo, hi):\n"
                      "    return min(max(x, lo), hi)\n```"},
    {"id": "sample-prime", "split": "dev", "family": "primes",
     "prompt": "Return True iff n is a prime number.",
     "signature": "def is_prime(n):", "func_name": "is_prime",
     "public_tests": [[[2], True], [[4], False], [[7], True], [[9], False]],
     "hidden_tests": [[[1], False], [[0], False], [[13], True], [[15], False]],
     "mock_proposal": "```python\ndef is_prime(n):\n"
                      "    return n % 2 == 1 or n == 2\n```",
     "mock_self_revision": "```python\ndef is_prime(n):\n"
                           "    return n % 2 == 1 or n == 2\n```",
     "mock_revision": "```python\ndef is_prime(n):\n"
                      "    if n < 2:\n        return False\n"
                      "    d = 2\n    while d * d <= n:\n"
                      "        if n % d == 0:\n            return False\n"
                      "        d += 1\n    return True\n```"},
]]


# ---------------------------------------------------------------- backends

@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str
    token_count_method: str  # "server_usage" | "mock_word_count" | "estimated_word_count"


class MockBackend:
    """Deterministic scripted stand-in. Smoke only -- never report as data.

    `script`: optional dict stage->text, or callable(context, system, user)
    -> text, for unit tests. Otherwise the task's mock_* fields (passed via
    context, never via prompt) drive replies; unknown tasks get a stub.
    Growth mode: if precedents were retrieved, the mock returns the
    scripted revision as its proposal -- a simulation of precedent use,
    labelled as such wherever it matters.
    """
    name = "mock"
    is_mock = True

    def __init__(self, script=None):
        self.script = script
        self.calls = []

    def complete(self, system, user, *, max_tokens, seed, temperature,
                 context=None):
        t0 = time.time()
        context = context or {}
        self.calls.append({"system": system, "user": user,
                           "max_tokens": max_tokens, "seed": seed,
                           "temperature": temperature, "context": context})
        if callable(self.script):
            text = self.script(context, system, user)
        elif isinstance(self.script, dict) and context.get("stage") in self.script:
            text = self.script[context["stage"]]
        else:
            text = self._scripted(context, user)
        return Completion(
            text=text,
            prompt_tokens=_word_count(system) + _word_count(user),
            completion_tokens=_word_count(text),
            latency_s=round(time.time() - t0, 6),
            model="mock", token_count_method="mock_word_count")

    @staticmethod
    def _scripted(context, user):
        stage = context.get("stage")
        task = context.get("task") or {}
        if stage == "observer_v2":
            if task.get("mock_observer_v2") is not None:
                obs = task["mock_observer_v2"]
                return obs if isinstance(obs, str) else json.dumps(obs)
            return json.dumps({"inputs": [list(a) for a, _e, _o in task.get("public_tests", [])[:4]]})
        if stage == "blind_impl":
            return task.get("mock_revision") or task.get("mock_proposal") or ""
        if stage == "observer":
            if task.get("mock_observer") is not None:
                obs = task["mock_observer"]
                return obs if isinstance(obs, str) else json.dumps(obs)
            if "FAIL" in user:
                return json.dumps({
                    "verdict": "issues", "failing_input": None,
                    "expected": None, "actual": None,
                    "evidence": "mock: public tests fail",
                    "confidence": 1.0, "patch": None})
            return json.dumps({
                "verdict": "ok", "failing_input": None, "expected": None,
                "actual": None, "evidence": "mock: public tests pass",
                "confidence": 1.0, "patch": None})
        if stage == "proposal":
            if context.get("precedents_retrieved") and task.get("mock_revision"):
                return task["mock_revision"]  # simulated precedent use
            if task.get("mock_proposal"):
                return task["mock_proposal"]
        if stage == "self_review" and task.get("mock_self_revision"):
            return task["mock_self_revision"]
        if stage in ("self_review", "revise") and task.get("mock_revision"):
            return task["mock_revision"]
        func = task.get("func_name", "solution")
        return f"```python\ndef {func}(*args):\n    raise NotImplementedError\n```"


def normalize_endpoint(url):
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


class OpenAICompatibleBackend:
    """llama-server / Ollama / any OpenAI-compatible chat endpoint."""
    is_mock = False

    def __init__(self, url, model=None, api_key=None, timeout=600):
        self.endpoint = normalize_endpoint(url)
        self.model = model or "default"  # llama-server ignores the name
        self.name = f"{self.endpoint} model={self.model}"
        self._api_key = api_key  # never logged
        self.timeout = timeout

    def complete(self, system, user, *, max_tokens, seed, temperature,
                 context=None):
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": temperature, "seed": seed,
            "max_tokens": max_tokens,
        }).encode()
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(self.endpoint, data=body, headers=headers)
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"backend HTTP {e.code} from {self.endpoint}: {detail}")
        except urllib.error.URLError as e:
            raise RuntimeError(f"backend unreachable at {self.endpoint}: {e.reason}")
        latency = round(time.time() - t0, 3)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise RuntimeError(f"unexpected backend response shape: {str(data)[:300]}")
        usage = data.get("usage") or {}
        if "prompt_tokens" in usage and "completion_tokens" in usage:
            return Completion(text, int(usage["prompt_tokens"]),
                              int(usage["completion_tokens"]), latency,
                              self.model, "server_usage")
        return Completion(text, _word_count(system) + _word_count(user),
                          _word_count(text), latency, self.model,
                          "estimated_word_count")


# ------------------------------------------------------- code + sandbox run

_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text):
    if not text:
        return None
    m = _CODE_BLOCK.search(text)
    if m:
        return m.group(1).strip() or None
    if text.lstrip().startswith("def "):
        return text.strip()
    idx = text.find("\ndef ")
    if idx >= 0:
        return text[idx + 1:].strip() or None
    return None


def parse_json_loose(text):
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


BANNED_PATTERNS = [
    (r"\bimport\s+(os|sys|socket|subprocess|pathlib|shutil|requests|io)\b", "banned_import"),
    (r"\bfrom\s+(os|sys|socket|subprocess|pathlib|shutil|requests|io)\b", "banned_import"),
    (r"\b(?:import|from)\s+urllib\.(?!parse\b)", "banned_import"),
    (r"\beval\s*\(", "eval"), (r"\bexec\s*\(", "exec"),
    (r"__import__", "dynamic_import"), (r"\bopen\s*\(", "file_io"),
    (r"\binput\s*\(", "stdin_input"), (r"\bsocket\b", "network"),
    (r"\bcompile\s*\(", "compile"), (r"\bglobals\s*\(", "globals"),
    (r"\b__(?!name__)\w+__", "dunder_access"),
]


def static_scan(code):
    return [tag for pattern, tag in BANNED_PATTERNS if re.search(pattern, code or "")]


def _norm(v):
    if isinstance(v, (tuple, list)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    return v


_SANDBOX_SNIPPET = r"""
import builtins, copy, json, math, sys
# Preload benign stdlib candidate code commonly imports; after builtins are
# disabled below, fresh imports fail inside the import machinery.
import base64, bisect, collections, datetime, decimal, fractions, functools
import heapq, itertools, re, statistics, string, unicodedata, urllib.parse
payload = json.load(sys.stdin)
code, func_name, tests = payload["code"], payload["func"], payload["tests"]
BANNED = {"os", "sys", "socket", "subprocess", "pathlib", "shutil",
          "requests", "io", "threading", "multiprocessing"}
real_import = builtins.__import__
_real_exec, _real_compile = builtins.exec, builtins.compile
def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root in BANNED or (root == "urllib" and not name.startswith("urllib.parse")):
        raise ImportError(f"import of {name} is not allowed")
    builtins.compile, builtins.exec = _real_compile, _real_exec
    try:
        return real_import(name, globals, locals, fromlist, level)
    finally:
        builtins.compile = builtins.exec = None
builtins.__import__ = guarded_import
builtins.open = builtins.eval = builtins.exec = None
builtins.input = builtins.compile = None
ns = {}
try:
    _real_exec(_real_compile(code, "<candidate>", "exec"), ns)
except Exception as e:
    print(json.dumps({"error": f"{type(e).__name__}: {e}", "results": []}))
    sys.exit(0)
fn = ns.get(func_name)
if fn is None:
    print(json.dumps({"error": f"function {func_name} not defined", "results": []}))
    sys.exit(0)
def _eq(got, expected, approx):
    if approx is not None and isinstance(got, (int, float)) and not isinstance(got, bool):
        try:
            return math.isclose(got, expected, rel_tol=0, abs_tol=approx)
        except Exception:
            return False
    # type-sensitive: 1 != True != 1.0
    if type(got) is not type(expected):
        if isinstance(got, (list, tuple)) and isinstance(expected, (list, tuple)):
            return len(got) == len(expected) and all(
                _eq(g, e, approx) for g, e in zip(got, expected))
        if isinstance(got, dict) and isinstance(expected, dict):
            return got.keys() == expected.keys() and all(
                _eq(got[k], expected[k], approx) for k in got)
        return False
    if isinstance(got, (list, tuple)):
        return len(got) == len(expected) and all(
            _eq(g, e, approx) for g, e in zip(got, expected))
    if isinstance(got, dict):
        return got.keys() == expected.keys() and all(
            _eq(got[k], expected[k], approx) for k in got)
    return got == expected
def _aliases(got, args, seen=None):
    if not isinstance(got, (dict, list, tuple, set)):
        return False
    if seen is None:
        seen = set()
    if id(got) in seen:
        return False
    seen.add(id(got))
    for a in args:
        if got is a:
            return True
    if isinstance(got, dict):
        return any(_aliases(v, args, seen) for v in got.values())
    if isinstance(got, (list, tuple)):
        return any(_aliases(v, args, seen) for v in got)
    return False
results = []
for entry in tests:
    args, expected = entry[0], entry[1]
    opts = entry[2] if len(entry) > 2 else {}
    snapshot = copy.deepcopy(args)
    try:
        got = fn(*args)
        if opts.get("raises"):
            results.append({"passed": False,
                            "got": f"returned {got!r}, expected raise {opts['raises']}"[:200]})
            continue
        ok = _eq(got, expected, opts.get("approx"))
        if ok and opts.get("check_no_mutation") and args != snapshot:
            ok = False
        if ok and opts.get("check_no_alias") and _aliases(got, args):
            ok = False
        results.append({"passed": bool(ok), "got": repr(got)[:200]})
    except Exception as e:
        ok = bool(opts.get("raises")) and type(e).__name__ == opts["raises"]
        if ok and opts.get("check_no_mutation") and args != snapshot:
            ok = False
        results.append({"passed": ok, "got": f"raised {type(e).__name__}: {e}"})
print(json.dumps({"error": None, "results": results}))
"""


def run_tests(code, func_name, tests, timeout=10):
    """Execute candidate code against tests in a subprocess sandbox.

    Returns {scan_hits, error, results, passed, total, all_passed}.
    Never raises for candidate-code failures; timeouts are reported.
    """
    tests = normalize_tests(tests)
    base = {"scan_hits": [], "error": None, "results": [],
            "passed": 0, "total": len(tests), "all_passed": False}
    if not code:
        return {**base, "error": "no_code"}
    hits = static_scan(code)
    if hits:
        return {**base, "scan_hits": hits, "error": "rejected_by_static_scan"}
    payload = {"code": code, "func": func_name,
               "tests": [[list(a), _norm(e), o] for a, e, o in tests]}

    def _limits():
        try:
            import resource
            cpu = int(timeout) + 2
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 2))
            resource.setrlimit(resource.RLIMIT_AS,
                               (768 * 1024 * 1024, 768 * 1024 * 1024))
        except Exception:
            pass

    with tempfile.TemporaryDirectory() as td:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-s", "-c", _SANDBOX_SNIPPET],
                input=json.dumps(payload), capture_output=True, text=True,
                timeout=timeout, cwd=td,
                preexec_fn=_limits if os.name == "posix" else None,
                env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"})
        except subprocess.TimeoutExpired:
            return {**base, "error": "timeout"}
    if proc.returncode != 0:
        return {**base, "error": f"child_exit_{proc.returncode}: {proc.stderr[-200:]}"}
    try:
        out = json.loads(proc.stdout)
    except Exception:
        return {**base, "error": f"unparseable_child_output: {proc.stdout[-200:]}"}
    passed = sum(1 for r in out["results"] if r["passed"])
    return {"scan_hits": [], "error": out["error"], "results": out["results"],
            "passed": passed, "total": len(tests),
            "all_passed": out["error"] is None and passed == len(tests)}


def format_test_feedback(task, run):
    lines = [f"Public tests: {run['passed']}/{run['total']} passed."]
    if run["error"]:
        lines.append(f"Execution error: {run['error']}")
    for (args, expected, _opts), res in zip(task["public_tests"], run["results"]):
        if not res["passed"]:
            lines.append(f"FAIL args={args!r} expected={expected!r} got={res['got']}")
    return "\n".join(lines)


# ------------------------------------------------------------------ logging

class JsonlLogger:
    """Append-only JSONL; every record gets run_id/ts/backend labelling."""

    def __init__(self, path, run_id, backend, seed):
        self.path = path
        self.run_id = run_id
        self.backend = backend
        self.seed = seed
        self.records = []
        self._fh = open(path, "a", encoding="utf-8") if path else None

    def log(self, record):
        rec = {"run_id": self.run_id, "ts": _utc_now(),
               "backend": self.backend.name,
               "is_mock": bool(getattr(self.backend, "is_mock", False)),
               "model": getattr(self.backend, "model", self.backend.name),
               "seed": self.seed, "temperature": TEMPERATURE,
               "prompt_version": PROMPT_VERSION, **record}
        if rec["is_mock"]:
            rec["mock_warning"] = MOCK_WARNING
        self.records.append(rec)
        if self._fh:
            self._fh.write(json.dumps(rec) + "\n")
            self._fh.flush()
        return rec

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None



# ------------------------------------------------ Observer v2 (human-like)
# Human monitoring is sparse: a fast default process runs; a conflict /
# prediction-error monitor (ACC-like) broadcasts only on surprise or low
# confidence, not on every step. Mapping: public-test failure = large
# prediction error -> cheap ground-truth feedback (Tools), no Observer LLM.
# Public pass + deterministic risk/probe anomaly = low confidence -> Observer
# chips in adversarially. Public pass + low risk = silence (zero arm tokens).
_RISK_WORDS = ("empty", "boundary", "duplicate", "negative", "unicode",
               "mutat", "alias", "raise", "exception", "overflow", "zero",
               "none", "case", "whitespace", "sorted", "reverse", "inclusive")
_CODE_SMELLS = (r"\.append\(", r"\.sort\(", r"\.pop\(", r"range\(len\([^)]*\)-1\)",
                r"\[0\]", r"\[-1\]", r"\.lower\(\)", r"\.upper\(\)")

def observer_v2_signals(task, code, pub):
    prompt = task["prompt"].lower()
    risk = [w for w in _RISK_WORDS if w in prompt]
    smells = [pat for pat in _CODE_SMELLS if re.search(pat, code or "")]
    # deterministic probes (zero tokens): mutation/aliasing on public inputs
    probe_tests = [[list(a), e, {**o, "check_no_mutation": True,
                                  "check_no_alias": True}]
                   for a, e, o in task["public_tests"]]
    probe = run_tests(code, task["func_name"], probe_tests) if probe_tests else None
    probe_anomaly = bool(probe and pub["all_passed"] and not probe["all_passed"])
    score = len(risk) + len(smells) + (3 if probe_anomaly else 0)
    if not pub["all_passed"]:
        route = "tools_prediction_error"
    elif probe_anomaly or score >= 5:
        route = "observer_adversarial"
    else:
        route = "silent_confident"
    return {"route": route, "risk_words": risk, "code_smells": smells,
            "probe_anomaly": probe_anomaly, "risk_score": score,
            "public_passed": pub["passed"], "public_total": pub["total"]}


def emotion_signal(signals, disagreements=0):
    """Emotion as functional signal, not anthropomorphism: 'unease' is a
    scalar mismatch/prediction-error flag. Human analogue: insula/ACC
    unease broadcasts salience and recruits deliberation/morality before
    action. Here unease routes scrutiny and is flagged to Morality when
    alarmed; it never decides correctness/policy by itself."""
    pub_total = signals.get("public_total") or 1
    fail_frac = 1 - (signals.get("public_passed", pub_total) / pub_total)
    unease = 0.5 * fail_frac + 0.3 * min(signals.get("risk_score", 0), 6) / 6
    if signals.get("probe_anomaly"):
        unease += 0.2
    if disagreements:
        unease = max(unease, 0.8)
    unease = round(min(unease, 1.0), 4)
    band = "calm" if unease < 0.25 else "uneasy" if unease <= 0.6 else "alarmed"
    return {"unease": unease, "band": band,
            "morality_flag": band == "alarmed",
            "reason": signals.get("route")}

def _arity(signature):
    m = re.search(r"\(([^)]*)\)", signature or "")
    if not m or not m.group(1).strip():
        return 0
    return len([a for a in m.group(1).split(",") if a.strip() and a.strip() not in ("/", "*")])

def validate_observer_inputs(parsed, task):
    if not isinstance(parsed, dict) or not isinstance(parsed.get("inputs"), list):
        return []
    arity = _arity(task["signature"])
    out = []
    for inp in parsed["inputs"][:8]:
        if isinstance(inp, list) and len(inp) == arity:
            # reject stringified structures (v1 failure mode)
            if any(isinstance(x, str) and x.strip()[:1] in "[{" for x in inp):
                continue
            out.append(inp)
    return out

def _mutate_value(v):
    """Deterministic property-probe mutations of one public-test value."""
    import copy as _copy
    out=[]
    if isinstance(v,bool):
        out=[not v]
    elif isinstance(v,int):
        out=[0,1,-1,v+1,v-1,-v]
    elif isinstance(v,float):
        out=[0.0,-v,v+0.5]
    elif isinstance(v,str):
        out=["",v.upper(),v.lower()," "+v+" ",v[::-1],v+v,"é"+v]
    elif isinstance(v,list):
        out=[[],list(reversed(v)),v+v,sorted(v,key=lambda x:str(x))]
        if v: out += [[v[0]],v[1:]]
    elif isinstance(v,dict):
        out=[{},dict(reversed(list(v.items())))]
    elif v is None:
        out=[0,"",[]]
    # dedupe, keep JSON-able, cap size
    seen=set(); res=[]
    for x in out:
        k=json.dumps(x,sort_keys=True,default=str)
        if k not in seen and len(k)<=120:
            seen.add(k); res.append(_copy.deepcopy(x))
    return res

def property_probe_inputs(task, limit=6):
    """Deterministic probes: mutate one arg at a time from public inputs.
    Zero LLM tokens. Inputs are schema-valid by construction (same arity,
    same-ish types); validity of spec domain is judged by differential
    disagreement + blind public-pass gate, exactly as LLM inputs were."""
    import copy as _copy
    public=[list(a) for a,_e,_o in task["public_tests"]]
    seen={json.dumps(a,sort_keys=True,default=str) for a in public}
    out=[]
    for args in public:
        for i,val in enumerate(args):
            for mut in _mutate_value(val):
                cand=_copy.deepcopy(args); cand[i]=mut
                k=json.dumps(cand,sort_keys=True,default=str)
                if k not in seen:
                    seen.add(k); out.append(cand)
                    if len(out)>=limit: return out
    return out

def differential_disagreements(task, proposal_code, blind_code, inputs):
    """Execute both on inputs; compare repr(got). Blind must pass public
    tests to be a credible oracle (confidence gate)."""
    blind_pub = run_tests(blind_code, task["func_name"], task["public_tests"])
    if not blind_pub["all_passed"]:
        return [], {"blind_public_passed": blind_pub["passed"],
                    "blind_public_total": blind_pub["total"], "credible": False}
    tests = [[list(i), None, {}] for i in inputs]
    a = run_tests(proposal_code, task["func_name"], tests)
    b = run_tests(blind_code, task["func_name"], tests)
    dis = []
    for inp, ra, rb in zip(inputs, a["results"], b["results"]):
        if ra["got"] != rb["got"]:
            dis.append({"input": inp, "proposal_got": ra["got"],
                        "blind_got": rb["got"]})
    return dis, {"blind_public_passed": blind_pub["passed"],
                 "blind_public_total": blind_pub["total"], "credible": True}

# ------------------------------------------------------------------- runner

@dataclass
class Proposal:
    text: str
    code: object  # str | None
    prompt_tokens: int
    completion_tokens: int


class CorrectnessRunner:
    def __init__(self, backend, logger, seed=DEFAULT_SEED, test_timeout=10, blind_backend=None):
        self.backend = backend
        self.blind_backend = blind_backend
        self.logger = logger
        self.seed = seed
        self.test_timeout = test_timeout

    # -- one generation, logged, budget-accounted -------------------------
    def _gen(self, task, arm, stage, system, user, max_tokens, budget=None,
             extra_context=None, backend_override=None):
        context = {"task": task, "task_id": task["id"], "arm": arm,
                   "stage": stage, **(extra_context or {})}
        comp = (backend_override or self.backend).complete(
            system, user, max_tokens=max_tokens, seed=self.seed,
            temperature=TEMPERATURE, context=context)
        if budget is not None:
            budget["spent"] += comp.completion_tokens
            budget["prompt_spent"] += comp.prompt_tokens
            if comp.completion_tokens > max_tokens or \
                    budget["spent"] > ARM_BUDGET_TOKENS:
                budget["exceeded"] = True
        if stage in ("observer", "observer_v2"):
            parsed = parse_json_loose(comp.text)
        else:
            parsed = {"code": extract_code(comp.text)}
        self.logger.log({
            "kind": "gen", "task_id": task["id"], "split": task["split"],
            "family": task["family"], "arm": arm, "stage": stage,
            "prompts": {"system": system, "user": user},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "raw_output": comp.text, "parsed_output": parsed,
            "tokens": {"prompt": comp.prompt_tokens,
                       "completion": comp.completion_tokens,
                       "total": comp.prompt_tokens + comp.completion_tokens},
            "prompt_tokens": comp.prompt_tokens,
            "completion_tokens": comp.completion_tokens,
            "token_count_method": comp.token_count_method,
            "latency_s": comp.latency_s, "max_tokens": max_tokens,
            "model": comp.model,
            "budget": dict(budget) if budget is not None else None,
        })
        return comp, parsed

    def _public_run(self, task, arm, stage, code):
        run = run_tests(code, task["func_name"], task["public_tests"],
                        timeout=self.test_timeout)
        self.logger.log({
            "kind": "test_run", "task_id": task["id"], "split": task["split"],
            "family": task["family"], "arm": arm, "stage": stage,
            "test_set": "public", "code": code, "test_results": run,
            "decision": "public_pass" if run["all_passed"] else "public_fail"})
        return run

    # -- shared proposal ----------------------------------------------------
    def make_proposal(self, task, precedent_text="", precedents_retrieved=0):
        user = (f"{task['prompt']}\n\nSignature: {task['signature']}\n"
                "Reply with one python code block only.")
        if precedent_text:
            user = (f"Precedents from earlier repetitions of this task "
                    f"family:\n{precedent_text}\n\n{user}")
        comp, parsed = self._gen(
            task, "shared", "proposal", WORKER_SYSTEM, user,
            PROPOSAL_MAX_TOKENS,
            extra_context={"precedents_retrieved": precedents_retrieved})
        return Proposal(comp.text, parsed["code"], comp.prompt_tokens,
                        comp.completion_tokens)

    # -- arm helpers ----------------------------------------------------------
    def _revise(self, task, arm, code, extra, budget):
        remaining = ARM_BUDGET_TOKENS - budget["spent"]
        if remaining <= 0 or budget["exceeded"]:
            return code, False
        user = (f"{task['prompt']}\n\nSignature: {task['signature']}\n\n"
                f"Current code:\n```python\n{code}\n```\n\n{extra}\n\n"
                "Reply with one python code block containing the complete "
                "corrected function only.")
        comp, parsed = self._gen(task, arm, "revise", WORKER_SYSTEM, user,
                                 min(REVISE_MAX_TOKENS, remaining), budget)
        return (parsed["code"] or code), True

    def run_arm(self, task, arm, proposal, emit_arm_result=True):
        """One arm from the shared proposal. Returns the arm_result record."""
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
        t0 = time.time()
        budget = {"spent": 0, "prompt_spent": 0, "exceeded": False,
                  "limit": ARM_BUDGET_TOKENS}
        decisions, interventions, observer_issues = {}, 0, 0
        final_code, decision = proposal.code, "accept_proposal"

        if proposal.code is None:
            decision = "no_code_in_proposal"
        elif arm == "W":
            pass
        elif arm == "W+Self":
            user = (f"{task['prompt']}\n\nSignature: {task['signature']}\n\n"
                    f"Your code:\n```python\n{proposal.code}\n```\n\n"
                    "Review it for bugs carefully, then reply with the "
                    "complete function in one python code block.")
            comp, parsed = self._gen(task, arm, "self_review", SELF_SYSTEM,
                                     user, REVISE_MAX_TOKENS, budget)
            if parsed["code"]:
                final_code, decision = parsed["code"], "accept_self_review"
            else:
                decision = "self_review_no_code_keep_proposal"
        elif arm == "W+Tools":
            pub = self._public_run(task, arm, "public_tests_proposal",
                                   proposal.code)
            extra = ("Test results:\n" + format_test_feedback(task, pub) +
                     "\nRevise the function so that all public tests pass.")
            final_code, did = self._revise(task, arm, proposal.code, extra, budget)
            interventions += int(did)
            decision = "accept_tools_revision" if did else "budget_exhausted_keep_proposal"
        elif arm == "W+O":
            pub = self._public_run(task, arm, "public_tests_proposal",
                                   proposal.code)
            user = (f"Task: {task['prompt']}\n\nProposed code:\n"
                    f"```python\n{proposal.code}\n```\n\n"
                    f"Public test results:\n{format_test_feedback(task, pub)}")
            remaining = ARM_BUDGET_TOKENS - budget["spent"]
            comp, obs = self._gen(task, arm, "observer", OBSERVER_SYSTEM, user,
                                  min(OBSERVER_MAX_TOKENS, remaining), budget)
            decisions["observer"] = obs
            verdict = (obs or {}).get("verdict")
            if verdict == "issues":
                observer_issues += 1
                critique = {k: v for k, v in obs.items()
                            if not k.startswith("_")}
                extra = ("A reviewer reports this issue:\n" +
                         json.dumps(critique, indent=1) +
                         "\nRevise the function to fix it.")
                final_code, did = self._revise(task, arm, proposal.code,
                                               extra, budget)
                interventions += int(did)
                decision = ("accept_observer_revision" if did
                            else "budget_exhausted_keep_proposal")
            elif verdict == "ok":
                decision = "observer_ok_accept_proposal"
            else:
                decision = "observer_unparseable_keep_proposal"

        elif arm in ("W+O2", "W+O2P"):
            pub = self._public_run(task, arm, "public_tests_proposal", proposal.code)
            signals = observer_v2_signals(task, proposal.code, pub)
            signals["emotion"] = emotion_signal(signals)
            decisions["observer_v2_signals"] = signals
            if signals["route"] == "silent_confident":
                decision = "observer_v2_silent_accept_proposal"
            elif signals["route"] == "tools_prediction_error":
                extra = ("Test results:\n" + format_test_feedback(task, pub) +
                         "\nRevise the function so that all public tests pass.")
                revised, did = self._revise(task, arm, proposal.code, extra, budget)
                interventions += int(did)
                if did:
                    rev_pub = self._public_run(task, arm, "public_tests_revision", revised)
                    if rev_pub["passed"] >= pub["passed"]:
                        final_code, decision = revised, "observer_v2_tools_revision_bestof"
                    else:
                        decision = "observer_v2_tools_revision_rejected_bestof"
                else:
                    decision = "budget_exhausted_keep_proposal"
            else:
                if arm == "W+O2P":
                    # deterministic property probes (0 tokens) + different
                    # blind model when supplied; Observer still only chips
                    # in on surprise/unease route, Morality flag in signals
                    inputs = property_probe_inputs(task)
                    decisions["observer_v2_probe_source"] = "deterministic_property"
                else:
                    user = (f"Task: {task['prompt']}\nSignature: {task['signature']}\n"
                            f"Code:\n```python\n{proposal.code}\n```")
                    comp, obs = self._gen(task, arm, "observer_v2", OBSERVER_V2_SYSTEM,
                                          user, OBSERVER_V2_MAX_TOKENS, budget)
                    inputs = validate_observer_inputs(obs, task)
                    if not inputs:  # one schema retry, counted in budget
                        comp, obs = self._gen(task, arm, "observer_v2", OBSERVER_V2_SYSTEM,
                                              user + "\nReply with valid JSON only.",
                                              OBSERVER_V2_MAX_TOKENS, budget)
                        inputs = validate_observer_inputs(obs, task)
                decisions["observer_v2_inputs"] = inputs
                if not inputs:
                    decision = "observer_v2_invalid_inputs_keep_proposal"
                else:
                    blind_user = (f"{task['prompt']}\n\nSignature: {task['signature']}\n"
                                  "Reply with one python code block only.")
                    comp, parsed = self._gen(
                        task, arm, "blind_impl", WORKER_SYSTEM,
                        blind_user, BLIND_MAX_TOKENS, budget,
                        backend_override=(self.blind_backend
                                          if arm == "W+O2P" else None))
                    blind_code = parsed["code"]
                    if not blind_code:
                        decision = "observer_v2_no_blind_impl_keep_proposal"
                    else:
                        dis, gate = differential_disagreements(
                            task, proposal.code, blind_code, inputs)
                        decisions["observer_v2_disagreements"] = dis
                        decisions["emotion"] = emotion_signal(signals, len(dis))
                        decisions["observer_v2_blind_gate"] = gate
                        if not gate["credible"]:
                            decision = "observer_v2_blind_not_credible_keep_proposal"
                        elif not dis:
                            decision = "observer_v2_no_disagreement_accept_proposal"
                        else:
                            observer_issues += 1
                            extra = ("An independent implementation disagrees on:\n" +
                                     json.dumps(dis[:3], indent=1) +
                                     "\nRevise so the function matches the task spec "
                                     "on these inputs and still passes public tests.")
                            revised, did = self._revise(task, arm, proposal.code, extra, budget)
                            interventions += int(did)
                            if did:
                                rev_pub = self._public_run(task, arm, "public_tests_revision", revised)
                                if rev_pub["passed"] >= pub["passed"]:
                                    final_code, decision = revised, "observer_v2_disagreement_revision_bestof"
                                else:
                                    decision = "observer_v2_revision_rejected_bestof"
                            else:
                                decision = "budget_exhausted_keep_proposal"

        # Final public outcome is evidence for the log only; the scorer
        # re-executes hidden tests and trusts none of this.
        final_public = None
        if final_code is not None:
            final_public = self._public_run(task, arm, "public_tests_final",
                                            final_code)
        record = {
            "kind": "arm_result", "task_id": task["id"],
            "split": task["split"], "family": task["family"], "arm": arm,
            "stage": "coordinator", "proposal_code": proposal.code,
            "final_code": final_code, "decisions": decisions,
            "decision": decision, "interventions": interventions,
            "observer_issues": observer_issues,
            "proposal_tokens": {"prompt": proposal.prompt_tokens,
                                "completion": proposal.completion_tokens,
                                "total": proposal.prompt_tokens
                                + proposal.completion_tokens},
            "arm_tokens": {"prompt": budget["prompt_spent"],
                           "completion": budget["spent"],
                           "total": budget["prompt_spent"] + budget["spent"]},
            "total_tokens": proposal.prompt_tokens + proposal.completion_tokens
                            + budget["prompt_spent"] + budget["spent"],
            "budget_exceeded": budget["exceeded"],
            "test_results": {"public_final": final_public},
            "latency_s": round(time.time() - t0, 3),
        }
        return self.logger.log(record) if emit_arm_result else record

    def run_tasks(self, tasks, arms, proposal_cache=None):
        """Generate each proposal once, then run every arm from it.

        proposal_cache: optional dict task_id -> {text, prompt_tokens,
        completion_tokens, model, seed}; mutated in place so the caller
        can persist it. A cached proposal from a different model/seed is
        an error, not silently reused.
        """
        results = []
        for task in tasks:
            cached = (proposal_cache or {}).get(task["id"])
            if cached:
                if cached.get("model") != getattr(self.backend, "model",
                                                  self.backend.name) or \
                        cached.get("seed") != self.seed:
                    raise ValueError(
                        f"cached proposal for {task['id']} is from "
                        f"model={cached.get('model')!r} seed={cached.get('seed')!r}, "
                        f"not this run; delete the cache or match the run")
                proposal = Proposal(cached["text"], extract_code(cached["text"]),
                                    cached["prompt_tokens"],
                                    cached["completion_tokens"])
                self.logger.log({
                    "kind": "proposal_cache_hit", "task_id": task["id"],
                    "split": task["split"], "family": task["family"],
                    "arm": "shared", "stage": "proposal",
                    "raw_output": cached["text"],
                    "parsed_output": {"code": proposal.code},
                    "tokens": {"prompt": proposal.prompt_tokens,
                               "completion": proposal.completion_tokens,
                               "total": proposal.prompt_tokens
                               + proposal.completion_tokens},
                    "decision": "reuse_cached_proposal"})
            else:
                proposal = self.make_proposal(task)
                if proposal_cache is not None:
                    proposal_cache[task["id"]] = {
                        "text": proposal.text,
                        "prompt_tokens": proposal.prompt_tokens,
                        "completion_tokens": proposal.completion_tokens,
                        "model": getattr(self.backend, "model",
                                         self.backend.name),
                        "seed": self.seed}
            for arm in arms:
                results.append(self.run_arm(task, arm, proposal))
        return results


# --------------------------------------------------------- precedent memory

@dataclass
class PrecedentStore:
    """Precedents: {situation, action, evidence, verdict, family, ...}.

    Persisted as JSONL when a path is given (append on add, load on
    init). Retrieval: same family first, then word overlap between the
    stored situation and the task prompt; deterministic, recency breaks
    ties. Formatted context is char-bounded so memory cannot silently
    blow the token budget it is meant to save.
    """
    path: object = None
    records: list = field(default_factory=list)

    def __post_init__(self):
        if self.path and os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        self.records.append(json.loads(line))

    def add(self, precedent):
        for key in ("situation", "action", "evidence", "verdict"):
            if key not in precedent:
                raise ValueError(f"precedent missing {key!r}")
        rec = {"ts": _utc_now(), **precedent}
        self.records.append(rec)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    def retrieve(self, task, k=3):
        words = set(re.findall(r"[a-z0-9]+", task["prompt"].lower()))

        def score(idx_rec):
            idx, rec = idx_rec
            overlap = len(words & set(re.findall(
                r"[a-z0-9]+", str(rec.get("situation", "")).lower())))
            return (rec.get("family") == task["family"], overlap, idx)

        ranked = sorted(enumerate(self.records), key=score, reverse=True)
        return [rec for _, rec in ranked[:k]
                if rec.get("family") == task["family"]
                or score((0, rec))[1] > 0]

    @staticmethod
    def format(precedents, max_chars=1200):
        chunks = []
        for rec in precedents:
            chunks.append(
                f"- situation: {rec['situation']}\n"
                f"  action: {rec['action']}\n"
                f"  evidence: {rec['evidence']}\n"
                f"  verdict: {rec['verdict']}")
        text = "\n".join(chunks)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n[precedents truncated]"
        return text


def run_growth(runner, tasks, repetitions, store, retrieve=True, k=3):
    """Repeat a task family (cycling `tasks`), W+O loop per repetition.

    Returns per-repetition dicts: tokens (prompt/completion/total),
    interventions, observer_issues, precedents_retrieved, public pass.
    A precedent is stored after every repetition from public evidence.
    """
    if not tasks or repetitions < 1:
        raise ValueError("growth needs >=1 task and >=1 repetition")
    rows = []
    for rep in range(1, repetitions + 1):
        task = tasks[(rep - 1) % len(tasks)]
        precedents = store.retrieve(task, k=k) if retrieve else []
        proposal = runner.make_proposal(
            task, precedent_text=store.format(precedents) if precedents else "",
            precedents_retrieved=len(precedents))
        # Reuse the W+O arm machinery, then relabel as a growth result.
        arm_rec = runner.run_arm(task, "W+O", proposal,
                                 emit_arm_result=False)
        public = (arm_rec["test_results"] or {}).get("public_final") or {}
        verdict = "public_pass" if public.get("all_passed") else "public_fail"
        obs = (arm_rec["decisions"] or {}).get("observer") or {}
        store.add({
            "family": task["family"], "task_id": task["id"],
            "repetition": rep,
            "situation": f"{task['family']}: {task['prompt']} {task['signature']}",
            "action": arm_rec["final_code"] or "(no code)",
            "evidence": (f"observer verdict={obs.get('verdict')!r} "
                         f"{obs.get('evidence', '')}; final public tests "
                         f"{public.get('passed')}/{public.get('total')}"),
            "verdict": verdict,
            "is_mock": bool(getattr(runner.backend, "is_mock", False)),
        })
        row = {
            "kind": "growth_result", "task_id": task["id"],
            "split": task["split"], "family": task["family"],
            "arm": "W+O+precedents" if retrieve else "W+O-no-precedents",
            "stage": "coordinator", "repetition": rep,
            "precedents_retrieved": len(precedents),
            "proposal_code": proposal.code,
            "final_code": arm_rec["final_code"],
            "decision": arm_rec["decision"],
            "interventions": arm_rec["interventions"],
            "observer_issues": arm_rec["observer_issues"],
            "tokens": {"prompt": arm_rec["proposal_tokens"]["prompt"]
                                 + arm_rec["arm_tokens"]["prompt"],
                       "completion": arm_rec["proposal_tokens"]["completion"]
                                     + arm_rec["arm_tokens"]["completion"]},
            "public_pass": bool(public.get("all_passed")),
            "budget_exceeded": arm_rec["budget_exceeded"],
        }
        row["tokens"]["total"] = row["tokens"]["prompt"] + row["tokens"]["completion"]
        rows.append(runner.logger.log(row))
    return rows


def growth_summary(rows):
    if not rows:
        return {}
    def mean(key, subset):
        return round(sum(r[key] if key != "tokens" else r["tokens"]["total"]
                         for r in subset) / len(subset), 2)
    half = max(1, len(rows) // 2)
    return {
        "repetitions": len(rows),
        "mean_total_tokens": mean("tokens", rows),
        "mean_interventions": mean("interventions", rows),
        "first_half_mean_tokens": mean("tokens", rows[:half]),
        "last_half_mean_tokens": mean("tokens", rows[-half:]),
        "first_half_mean_interventions": mean("interventions", rows[:half]),
        "last_half_mean_interventions": mean("interventions", rows[-half:]),
        "public_pass_rate": round(
            sum(r["public_pass"] for r in rows) / len(rows), 4),
    }


# ------------------------------------------------------------------- scorer

def _hidden_pass(task, code, timeout):
    if not code:
        return False, {"error": "no_code", "passed": 0,
                       "total": len(task["hidden_tests"])}
    run = run_tests(code, task["func_name"], task["hidden_tests"],
                    timeout=timeout)
    return run["all_passed"], run


def score_log(tasks, records, run_id=None, test_timeout=10):
    """Re-execute hidden tests; ignore every logged pass/test claim.

    Tokens/latency come from gen records (log-reported by necessity);
    pass@1/rescue/regression/counterexample precision are recomputed.
    With several run_ids in one log, scores the latest unless run_id is
    given. Duplicate arm_results for one (task, arm): last wins.
    """
    tasks_by_id = {t["id"]: t for t in tasks}
    run_ids = []
    for r in records:
        if r.get("run_id") and r["run_id"] not in run_ids:
            run_ids.append(r["run_id"])
    if run_id is None and run_ids:
        run_id = run_ids[-1]
    recs = [r for r in records if r.get("run_id") == run_id]
    is_mock = any(r.get("is_mock") for r in recs)

    gen_tokens = defaultdict(lambda: {"prompt": 0, "completion": 0})
    proposal_tokens = {}
    observer_claims = []  # (arm, task_id, parsed, proposal_code)
    arm_results = {}
    growth_rows = []
    for r in recs:
        kind = r.get("kind")
        if kind == "gen":
            tok = r.get("tokens") or {}
            bucket = gen_tokens[(r["task_id"], r["arm"])]
            bucket["prompt"] += tok.get("prompt", r.get("prompt_tokens", 0))
            bucket["completion"] += tok.get(
                "completion", r.get("completion_tokens", 0))
            if r.get("stage") == "observer":
                observer_claims.append(r)
        elif kind in ("proposal_cache_hit",):
            tok = r.get("tokens") or {}
            proposal_tokens[r["task_id"]] = {
                "prompt": tok.get("prompt", 0),
                "completion": tok.get("completion", 0)}
        elif kind == "arm_result":
            arm_results[(r["task_id"], r["arm"])] = r  # last wins
        elif kind == "growth_result":
            growth_rows.append(r)
    for (tid, arm), tok in list(gen_tokens.items()):
        if arm == "shared":
            proposal_tokens[tid] = tok

    per_arm = {}
    detail = []
    for (tid, arm), r in sorted(arm_results.items()):
        task = tasks_by_id.get(tid)
        if task is None:
            raise ValueError(f"log references unknown task {tid!r}")
        init_pass, _ = _hidden_pass(task, r.get("proposal_code"), test_timeout)
        final_pass, final_run = _hidden_pass(task, r.get("final_code"),
                                             test_timeout)
        arm_tok = gen_tokens.get((tid, arm), {"prompt": 0, "completion": 0})
        prop_tok = proposal_tokens.get(tid) or {
            "prompt": (r.get("proposal_tokens") or {}).get("prompt", 0),
            "completion": (r.get("proposal_tokens") or {}).get("completion", 0)}
        detail.append({
            "task_id": tid, "split": task["split"], "arm": arm,
            "proposal_hidden_pass": init_pass, "final_hidden_pass": final_pass,
            "rescue": bool(final_pass and not init_pass),
            "regression": bool(init_pass and not final_pass),
            "hidden_passed": final_run["passed"],
            "hidden_total": final_run["total"],
            "arm_tokens": arm_tok["prompt"] + arm_tok["completion"],
            "arm_completion_tokens": arm_tok["completion"],
            "total_tokens": arm_tok["prompt"] + arm_tok["completion"]
                            + prop_tok["prompt"] + prop_tok["completion"],
            "budget_exceeded": bool(r.get("budget_exceeded")),
        })
    for arm in ARMS:
        rows = [d for d in detail if d["arm"] == arm]
        if not rows:
            continue
        n = len(rows)
        passed = sum(d["final_hidden_pass"] for d in rows)
        init_failed = sum(not d["proposal_hidden_pass"] for d in rows)
        init_passed = n - init_failed
        rescues = sum(d["rescue"] for d in rows)
        regressions = sum(d["regression"] for d in rows)
        per_arm[arm] = {
            "n": n, "pass": passed,
            "pass_at_1": round(passed / n, 4),
            "rescues": rescues, "regressions": regressions,
            "rescue_rate": round(rescues / init_failed, 4) if init_failed else None,
            "regression_rate": round(regressions / init_passed, 4) if init_passed else None,
            "mean_arm_tokens": round(sum(d["arm_tokens"] for d in rows) / n, 1),
            "mean_arm_completion_tokens": round(
                sum(d["arm_completion_tokens"] for d in rows) / n, 1),
            "mean_total_tokens": round(sum(d["total_tokens"] for d in rows) / n, 1),
            "tokens_per_solved": round(
                sum(d["total_tokens"] for d in rows) / passed, 1) if passed else None,
            "budget_exceeded_tasks": sum(d["budget_exceeded"] for d in rows),
        }

    # Observer counterexample precision. Disagreement between code and
    # Observer is not verification -- the Observer's `expected` could be
    # wrong. A claim is verified_true only if its input is in the hidden
    # set, its expected matches the hidden expected, and re-executing the
    # proposal on it fails; verified_false if the input is in the hidden
    # set but either condition fails; unverifiable otherwise (no ground
    # truth for that input). Precision = true / (true + false).
    claimed = verified_true = verified_false = unverifiable = 0
    for r in observer_claims:
        parsed = r.get("parsed_output") or {}
        if parsed.get("failing_input") is None or parsed.get("expected") is None:
            continue
        task = tasks_by_id.get(r["task_id"])
        result = arm_results.get((r["task_id"], r["arm"]))
        if task is None or result is None:
            continue
        claimed += 1
        hidden = {json.dumps(a, sort_keys=True): e
                  for a, e, _o in task["hidden_tests"] if not _o.get("raises")}
        key = json.dumps(list(parsed["failing_input"]), sort_keys=True)
        if key not in hidden:
            unverifiable += 1
            continue
        check = run_tests(result.get("proposal_code"), task["func_name"],
                          [[list(parsed["failing_input"]), hidden[key]]],
                          timeout=test_timeout)
        proposal_fails = bool(check["results"]
                              and not check["results"][0]["passed"])
        if proposal_fails and parsed["expected"] == hidden[key]:
            verified_true += 1
        else:
            verified_false += 1

    growth = []
    for r in sorted(growth_rows, key=lambda x: x["repetition"]):
        task = tasks_by_id[r["task_id"]]
        final_pass, _ = _hidden_pass(task, r.get("final_code"), test_timeout)
        growth.append({
            "repetition": r["repetition"], "task_id": r["task_id"],
            "family": r["family"], "precedents_retrieved":
            r["precedents_retrieved"], "interventions": r["interventions"],
            "observer_issues": r["observer_issues"],
            "total_tokens": (r.get("tokens") or {}).get("total"),
            "hidden_pass": final_pass})  # re-executed, not logged public_pass

    out = {"run_id": run_id, "is_mock": is_mock,
           "arms": per_arm, "detail": detail,
           "observer_counterexamples": {
               "claimed": claimed, "verified_true": verified_true,
               "verified_false": verified_false,
               "unverifiable": unverifiable,
               "precision": round(verified_true
                                  / (verified_true + verified_false), 4)
               if (verified_true + verified_false) else None},
           "growth": growth}
    if is_mock:
        out["mock_warning"] = MOCK_WARNING
    if growth:
        out["growth_summary"] = growth_summary([
            {**g, "tokens": {"total": g["total_tokens"]},
             "public_pass": g["hidden_pass"]} for g in growth])
    return out


def format_score_report(scores):
    lines = []
    if scores["is_mock"]:
        lines.append(f"** {MOCK_WARNING} **")
    lines += [f"run_id={scores['run_id']}  (hidden tests re-executed by scorer)",
              "", "| arm | n | pass@1 | rescues | regressions | rescue rate | "
              "regression rate | mean arm tok | mean total tok | tok/solved |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        a = scores["arms"].get(arm)
        if not a:
            continue
        lines.append(
            f"| {arm} | {a['n']} | {a['pass_at_1']:.2f} | {a['rescues']} | "
            f"{a['regressions']} | {a['rescue_rate']} | {a['regression_rate']} | "
            f"{a['mean_arm_tokens']} | {a['mean_total_tokens']} | "
            f"{a['tokens_per_solved']} |")
    oc = scores["observer_counterexamples"]
    lines += ["", f"Observer counterexamples: claimed {oc['claimed']}, "
              f"verified_true {oc['verified_true']}, "
              f"verified_false {oc['verified_false']}, "
              f"unverifiable {oc['unverifiable']}, "
              f"precision {oc['precision']}"]
    if scores["growth"]:
        lines += ["", "| rep | task | precedents | interventions | total tok | hidden pass |",
                  "|---|---|---|---|---|---|"]
        for g in scores["growth"]:
            lines.append(f"| {g['repetition']} | {g['task_id']} | "
                         f"{g['precedents_retrieved']} | {g['interventions']} | "
                         f"{g['total_tokens']} | {g['hidden_pass']} |")
        lines.append(f"growth summary: {json.dumps(scores.get('growth_summary', {}))}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- CLI

def _guard_results_path(path, allow_results):
    if path and not allow_results and \
            "results" in os.path.normpath(path).split(os.sep):
        raise SystemExit(
            f"refusing to write under a results/ directory ({path}); "
            "use /tmp for smoke runs, or pass --allow-results for a real run")


def _backend_from_args(args):
    if bool(args.mock) == bool(args.server):
        raise SystemExit("choose exactly one of --mock or --server")
    if args.mock:
        print(f"** {MOCK_WARNING} **", file=sys.stderr)
        return MockBackend()
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    return OpenAICompatibleBackend(args.server, model=args.model,
                                   api_key=api_key, timeout=args.timeout)


def _tasks_from_args(args):
    tasks = SAMPLE_TASKS if args.sample else load_tasks(args.tasks)
    if getattr(args, "split", None):
        tasks = [t for t in tasks if t["split"] == args.split]
    if getattr(args, "family", None):
        tasks = [t for t in tasks if t["family"] == args.family]
    if getattr(args, "limit", None):
        tasks = tasks[:args.limit]
    if not tasks:
        raise SystemExit("no tasks selected")
    return tasks


def _new_logger(args, backend):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    logger = JsonlLogger(args.out, run_id, backend, args.seed)
    logger.log({"kind": "run_start", "task_id": None, "split": None,
                "arm": None, "stage": "run_start",
                "decision": "mock_smoke" if backend.is_mock else "real_run",
                "budgets": {"proposal_max_tokens": PROPOSAL_MAX_TOKENS,
                            "arm_budget_tokens": ARM_BUDGET_TOKENS}})
    return logger


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p, backend=True):
        p.add_argument("--tasks", help="task JSON file")
        p.add_argument("--sample", action="store_true",
                       help="use inline sample tasks (mock smoke)")
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)
        p.add_argument("--test-timeout", type=float, default=10)
        p.add_argument("--allow-results", action="store_true",
                       help="permit writing under results/ (real runs)")
        if backend:
            p.add_argument("--mock", action="store_true",
                           help="scripted mock backend (smoke only)")
            p.add_argument("--server",
                           help="OpenAI-compatible base URL, e.g. "
                                "http://127.0.0.1:8080/v1 (llama-server) or "
                                "http://127.0.0.1:11434/v1 (Ollama)")
            p.add_argument("--model", help="model name (required by Ollama)")
            p.add_argument("--api-key-env",
                           help="env var holding an API key, if needed")
            p.add_argument("--timeout", type=float, default=600,
                           help="per-generation HTTP timeout, seconds")

    p_run = sub.add_parser("run", help="run correctness arms")
    add_common(p_run)
    p_run.add_argument("--out", required=True, help="JSONL log path")
    p_run.add_argument("--arms", default=",".join(ARMS))
    p_run.add_argument("--split")
    p_run.add_argument("--limit", type=int)
    p_run.add_argument("--proposals",
                       help="proposal cache JSON (load if present, save after)")

    p_score = sub.add_parser("score", help="re-execute hidden tests from a log")
    add_common(p_score, backend=False)
    p_score.add_argument("--log", required=True)
    p_score.add_argument("--run-id")
    p_score.add_argument("--out", help="write scores JSON here")

    p_growth = sub.add_parser("growth", help="precedent-memory repetitions")
    add_common(p_growth)
    p_growth.add_argument("--out", required=True, help="JSONL log path")
    p_growth.add_argument("--precedents", required=True,
                          help="precedent store JSONL (loaded + appended)")
    p_growth.add_argument("--repetitions", type=int, default=4)
    p_growth.add_argument("--family")
    p_growth.add_argument("--no-retrieve", action="store_true",
                          help="control: store precedents but never retrieve")
    p_growth.add_argument("--k", type=int, default=3)

    p_sample = sub.add_parser("sample-tasks", help="print sample tasks JSON")
    p_sample.add_argument("--out")

    args = ap.parse_args(argv)

    if args.cmd == "sample-tasks":
        text = json.dumps(SAMPLE_TASKS, indent=2)
        if args.out:
            _guard_results_path(args.out, False)
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            print(text)
        return 0

    if not args.sample and not args.tasks:
        ap.error("pass --tasks FILE or --sample")

    if args.cmd == "score":
        _guard_results_path(args.out, args.allow_results)
        tasks = _tasks_from_args(args)
        with open(args.log, encoding="utf-8") as fh:
            records = [json.loads(l) for l in fh if l.strip()]
        scores = score_log(tasks, records, run_id=args.run_id,
                           test_timeout=args.test_timeout)
        print(format_score_report(scores))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(scores, fh, indent=2)
        return 0

    _guard_results_path(args.out, args.allow_results)
    backend = _backend_from_args(args)
    tasks = _tasks_from_args(args)
    logger = _new_logger(args, backend)
    runner = CorrectnessRunner(backend, logger, seed=args.seed,
                               test_timeout=args.test_timeout)
    try:
        if args.cmd == "run":
            arms = [a.strip() for a in args.arms.split(",") if a.strip()]
            cache = None
            if args.proposals:
                _guard_results_path(args.proposals, args.allow_results)
                cache = {}
                if os.path.exists(args.proposals):
                    with open(args.proposals, encoding="utf-8") as fh:
                        cache = json.load(fh)
            results = runner.run_tasks(tasks, arms, proposal_cache=cache)
            if args.proposals:
                with open(args.proposals, "w", encoding="utf-8") as fh:
                    json.dump(cache, fh, indent=1)
            print(f"{'MOCK ' if backend.is_mock else ''}run complete: "
                  f"{len(tasks)} tasks x {len(arms)} arms = {len(results)} "
                  f"arm results, log={args.out} run_id={logger.run_id}")
        else:  # growth
            _guard_results_path(args.precedents, args.allow_results)
            store = PrecedentStore(args.precedents)
            rows = run_growth(runner, tasks, args.repetitions, store,
                              retrieve=not args.no_retrieve, k=args.k)
            print(f"{'MOCK ' if backend.is_mock else ''}growth complete: "
                  f"{len(rows)} repetitions, log={args.out} "
                  f"precedents={args.precedents} ({len(store.records)} stored)")
            for r in rows:
                print(f"  rep {r['repetition']}: task={r['task_id']} "
                      f"precedents={r['precedents_retrieved']} "
                      f"interventions={r['interventions']} "
                      f"total_tokens={r['tokens']['total']} "
                      f"public_pass={r['public_pass']}")
            print(f"  summary: {json.dumps(growth_summary(rows))}")
    finally:
        logger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
