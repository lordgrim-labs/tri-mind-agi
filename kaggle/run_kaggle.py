#!/usr/bin/env python3
"""Tri-mind correctness real run — Kaggle (T4 x2) runner.

Self-contained when built by build_standalone.py: the frozen harness
(harness/correctness.py) and the frozen task set
(tasks/correctness-hard-v1.json, reference solutions STRIPPED) are
embedded as a gzipped base64 payload, so the single pushed script needs
no dataset attachment and no repo clone. Run directly from the repo it
falls back to importing harness/correctness.py and reading the tasks
file, which is how the local mock validation exercises the same code.

Sequence (pre-registered order): split dev (25) all four arms
W / W+Self / W+Tools / W+O -> score; then held-out A (25) -> score;
then B (25) -> score. Budgets/temperature/seed are the harness's own
(proposal <=320, arm <=800 additional, temp 0, seed 42).

Backend: Hugging Face transformers, one resident instruct model,
greedy decoding, real tokenizer token counts. Default model
ibm-granite/granite-4.0-micro (3B instruct, same family as the 9 Dec
policy run) in fp16 — T4 has no bf16, and 3B fp16 fits one 16 GB T4,
so no quantization confound vs the Dell Q4_K_M device run (the dtype
difference is recorded in the manifest, not hidden). Override with
MODEL_ID=Qwen/Qwen2.5-Coder-3B-Instruct etc.

Env knobs:
  MODEL_ID            HF model id (default above)
  TRI_MIND_SPLITS     comma list, default "dev,A,B"
  TRI_MIND_LIMIT      tasks per split (smoke only; default all)
  TRI_MIND_OUT        output dir (default /kaggle/working/tri-mind-out
                      on Kaggle, else ./tri-mind-out)
  TRI_MIND_SKIP_PIP   1 = smoke-test preinstalled stack only, no
                      isolated fallback install either (deps are never
                      pip-installed into site-packages; see ensure_deps)
  TRI_MIND_MOCK       1 = mock backend, 1 task (pipeline smoke ONLY)

Outputs per split: <split>.jsonl (full harness log), <split>.scores.json,
<split>.report.txt; plus manifest.json (model, GPU, library versions,
payload hashes, per-split wall time). Nothing here fabricates numbers:
mock output is labelled mock by the harness itself.
"""
import argparse
import base64
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid

# Filled in by build_standalone.py; empty when run from the repo tree.
_EMBEDDED_B64 = ""

DEFAULT_MODEL = "ibm-granite/granite-4.0-micro"
ARMS = ["W", "W+Tools", "W+O2", "W+O2P"]
BLIND_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"


# ---------------------------------------------------------------- payload
def _load_embedded():
    raw = gzip.decompress(base64.b64decode(_EMBEDDED_B64))
    return json.loads(raw.decode("utf-8"))


def load_harness_and_tasks():
    """Return (correctness_module, tasks_list, provenance_dict)."""
    if _EMBEDDED_B64:
        payload = _load_embedded()
        import types
        mod = types.ModuleType("correctness_embedded")
        mod.__dict__["__file__"] = "<embedded correctness.py>"
        exec(compile(payload["correctness_py"], "correctness.py", "exec"),
             mod.__dict__)
        tasks = [mod.normalize_task(t) for t in payload["tasks"]["tasks"]]
        return mod, tasks, payload["provenance"]
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    sys.path.insert(0, os.path.join(repo, "harness"))
    import correctness as mod  # noqa: E402
    tasks_path = os.environ.get("TRI_MIND_TASKS") or os.path.join(repo, "tasks", "correctness-hard-v1.json")
    tasks = mod.load_tasks(tasks_path)
    for t in tasks:  # same hygiene as the embedded payload
        for k in ("reference", "reference_solution", "spec"):
            t.pop(k, None)
    prov = {"source": "repo tree (not embedded)",
            "correctness_py_sha256": _sha256_file(
                os.path.join(repo, "harness", "correctness.py")),
            "tasks_sha256": _sha256_file(tasks_path)}
    return mod, tasks, prov


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- backend
class TransformersBackend:
    """Harness backend interface over a local HF causal LM (greedy)."""
    is_mock = False

    def __init__(self, model_id, mod, device=None):
        self._mod = mod
        self.model = model_id
        self.name = f"transformers:{model_id}"
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        dm = ({"": device} if device and torch.cuda.is_available()
              else "auto" if torch.cuda.is_available() else None)
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype, device_map=dm)
        self.lm.eval()
        self.dtype = str(dtype)
        self.device = str(next(self.lm.parameters()).device)

    def complete(self, system, user, *, max_tokens, seed, temperature,
                 context=None):
        torch = self._torch
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
        try:
            prompt = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            prompt = f"{system}\n\n{user}\n"
        enc = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = int(enc["input_ids"].shape[1])
        torch.manual_seed(seed)
        t0 = time.time()
        with torch.no_grad():
            out = self.lm.generate(
                **enc, max_new_tokens=max_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self.tokenizer.pad_token_id)
        latency = round(time.time() - t0, 3)
        new_ids = out[0][prompt_tokens:]
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
        return self._mod.Completion(
            text=text, prompt_tokens=prompt_tokens,
            completion_tokens=int(new_ids.shape[0]), latency_s=latency,
            model=self.model, token_count_method="tokenizer_ids")


# Fallback pins, used ONLY inside an isolated --target directory (see
# ensure_deps). Never installed into Kaggle's site-packages: the pinned
# downgrade on 15 Dec clashed with Kaggle's preinstalled stack
# (keras_nlp crash) before any generation.
_FALLBACK_PINS = ["transformers==4.56.2", "huggingface-hub==0.36.0",
                  "accelerate==1.12.0"]
# model-id fragment -> transformers model_type that must be registered
# for AutoModelForCausalLM to load it (granite-4.0* checkpoints carry
# model_type "granitemoehybrid", added to transformers in May 2025).
_KNOWN_MODEL_TYPES = {"granite-4.0": "granitemoehybrid"}


def _smoke_deps(model_id):
    """Import smoke check, run BEFORE any model download.

    Imports the preinstalled torch/transformers/accelerate stack and
    the exact classes the backend uses, prints versions, and (for
    known model families) verifies the architecture is registered.
    Returns a versions dict; raises on any failure.
    """
    import accelerate
    import huggingface_hub
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    versions = {"python": sys.version.split()[0],
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "accelerate": accelerate.__version__,
                "huggingface_hub": huggingface_hub.__version__}
    for fragment, model_type in _KNOWN_MODEL_TYPES.items():
        if fragment in model_id:
            from transformers.models.auto.configuration_auto import (
                CONFIG_MAPPING)
            if model_type not in CONFIG_MAPPING:
                raise ImportError(
                    f"transformers {transformers.__version__} does not "
                    f"register model_type {model_type!r} needed by "
                    f"{model_id}")
            versions["model_type_checked"] = model_type
    print("deps smoke OK:", json.dumps(versions), flush=True)
    return versions


def ensure_deps(model_id=DEFAULT_MODEL):
    """Use the preinstalled stack; never downgrade it in place.

    History: unpinned `pip install -U` (14 Dec) pulled an incompatible
    transformers/huggingface-hub combo (ImportError
    _normalize_chat_messages); exact pins installed into Kaggle's
    site-packages (15 Dec) downgraded transformers/huggingface-hub
    under Kaggle's preinstalled stack and crashed (keras_nlp). Both
    died before generation, no data.

    Strategy: smoke-test the preinstalled stack first and use it as-is
    when the imports the backend needs work. Only if that smoke fails,
    install the pinned set into an isolated directory with
    `pip install --target` (site-packages untouched, so nothing else
    in Kaggle's stack can clash) and re-exec this script once with
    that directory first on PYTHONPATH — a fresh interpreter, because
    a half-failed transformers import leaves broken modules cached in
    sys.modules that a sys.path tweak cannot reliably undo. The
    re-exec marker prevents any install loop: if the isolated stack
    also fails the smoke, the error propagates and the kernel log
    shows both failures.
    """
    if os.environ.get("TRI_MIND_SKIP_PIP") == "1":
        versions = _smoke_deps(model_id)
        return {"strategy": "skipped pip (TRI_MIND_SKIP_PIP=1)",
                "versions": versions}
    try:
        versions = _smoke_deps(model_id)
        strategy = ("preinstalled stack (isolated --target fallback)"
                    if os.environ.get("TRI_MIND_DEPS_REEXEC") == "1"
                    else "preinstalled stack, no pip install")
        return {"strategy": strategy, "versions": versions}
    except Exception as exc:
        if os.environ.get("TRI_MIND_DEPS_REEXEC") == "1":
            raise
        print(f"deps smoke FAILED on preinstalled stack: "
              f"{type(exc).__name__}: {exc}", flush=True)
    target = os.environ.get("TRI_MIND_DEPS_DIR") or os.path.join(
        "/kaggle/working" if os.path.isdir("/kaggle/working")
        else "/tmp", "tri-mind-deps")
    cmd = [sys.executable, "-m", "pip", "install", "-q",
           "--target", target] + _FALLBACK_PINS
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    env = dict(os.environ)
    env["TRI_MIND_DEPS_REEXEC"] = "1"
    env["PYTHONPATH"] = target + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"re-exec with isolated deps at {target} "
          f"(site-packages untouched)", flush=True)
    sys.stdout.flush()
    os.execvpe(sys.executable,
               [sys.executable, os.path.abspath(__file__)] + sys.argv[1:],
               env)


# ---------------------------------------------------------------- run
def run_split(mod, backend, tasks, split, out_dir, limit=None, blind_backend=None):
    sel = [t for t in tasks if t["split"] == split]
    if limit:
        sel = sel[:limit]
    if not sel:
        raise SystemExit(f"no tasks for split {split!r}")
    log_path = os.path.join(out_dir, f"{split}.jsonl")
    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
        done = set()
        with open(log_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("kind") == "arm_result":
                        done.add((r["task_id"], r["arm"]))
        want = {(t["id"], a) for t in sel for a in ARMS}
        if want <= done:
            print(f"[{split}] complete log already present, scoring only",
                  flush=True)
            return _score(mod, sel, log_path, split, out_dir), 0.0
        aside = log_path + ".partial-" + time.strftime("%Y%m%dT%H%M%SZ",
                                                        time.gmtime())
        os.rename(log_path, aside)
        print(f"[{split}] partial log moved to {aside}; rerunning split",
              flush=True)
    run_id = (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-"
              + uuid.uuid4().hex[:8])
    logger = mod.JsonlLogger(log_path, run_id, backend, mod.DEFAULT_SEED)
    logger.log({"kind": "run_start", "task_id": None, "split": split,
                "arm": None, "stage": "run_start",
                "decision": "mock_smoke" if backend.is_mock else "real_run",
                "budgets": {"proposal_max_tokens": mod.PROPOSAL_MAX_TOKENS,
                            "arm_budget_tokens": mod.ARM_BUDGET_TOKENS}})
    runner = mod.CorrectnessRunner(backend, logger, seed=mod.DEFAULT_SEED, blind_backend=blind_backend)
    t0 = time.time()
    try:
        results = runner.run_tasks(sel, ARMS)
    finally:
        logger.close()
    wall = round(time.time() - t0, 1)
    print(f"[{split}] {len(sel)} tasks x {len(ARMS)} arms = "
          f"{len(results)} arm results in {wall}s, log={log_path}",
          flush=True)
    return _score(mod, sel, log_path, split, out_dir), wall


def _score(mod, sel, log_path, split, out_dir):
    with open(log_path, encoding="utf-8") as fh:
        records = [json.loads(l) for l in fh if l.strip()]
    scores = mod.score_log(sel, records)
    report = mod.format_score_report(scores)
    print(report, flush=True)
    with open(os.path.join(out_dir, f"{split}.scores.json"), "w",
              encoding="utf-8") as fh:
        json.dump(scores, fh, indent=2)
    with open(os.path.join(out_dir, f"{split}.report.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(report + "\n")
    return scores


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mock", action="store_true",
                    help="mock backend, 1 dev task (smoke only)")
    ap.add_argument("--model", default=os.environ.get("MODEL_ID",
                                                      DEFAULT_MODEL))
    ap.add_argument("--splits",
                    default=os.environ.get("TRI_MIND_SPLITS", "dev,A,B"))
    ap.add_argument("--limit", type=int,
                    default=int(os.environ["TRI_MIND_LIMIT"])
                    if os.environ.get("TRI_MIND_LIMIT") else None)
    ap.add_argument("--out", default=os.environ.get("TRI_MIND_OUT") or (
        "/kaggle/working/tri-mind-out" if os.path.isdir("/kaggle/working")
        else os.path.join(os.getcwd(), "tri-mind-out")))
    args = ap.parse_args(argv)
    mock = args.mock or os.environ.get("TRI_MIND_MOCK") == "1"
    os.makedirs(args.out, exist_ok=True)
    mod, tasks, prov = load_harness_and_tasks()
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    blind_backend = None
    limit = args.limit
    manifest = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime()),
                "mock": mock, "model": None if mock else args.model,
                "splits": splits, "limit": limit, "arms": ARMS,
                "seed": mod.DEFAULT_SEED, "temperature": mod.TEMPERATURE,
                "provenance": prov, "per_split_wall_s": {}}
    if mock:
        print(f"** {mod.MOCK_WARNING} **", flush=True)
        backend = mod.MockBackend()
        splits, limit = splits[:1], 1
    else:
        # Smoke check (imports + versions) happens inside ensure_deps,
        # before TransformersBackend downloads the model.
        manifest["deps"] = ensure_deps(args.model)
        manifest["versions"] = manifest["deps"]["versions"]
        import torch
        manifest["cuda"] = {
            "available": torch.cuda.is_available(),
            "devices": [torch.cuda.get_device_name(i)
                        for i in range(torch.cuda.device_count())]}
        print("cuda:", manifest["cuda"], flush=True)
        backend = TransformersBackend(args.model, mod, device="cuda:0")
        manifest["dtype"] = backend.dtype
        manifest["device"] = backend.device
        blind_backend = TransformersBackend(
            os.environ.get("BLIND_MODEL_ID", BLIND_MODEL), mod,
            device="cuda:1" if manifest["cuda"]["devices"].__len__() > 1 else "cuda:0")
        manifest["blind_model"] = blind_backend.model
        manifest["blind_device"] = blind_backend.device
    for split in splits:
        _, wall = run_split(mod, backend, tasks, split, args.out, limit, blind_backend=blind_backend)
        manifest["per_split_wall_s"][split] = wall
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())
    with open(os.path.join(args.out, "manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print("manifest:", json.dumps(manifest, indent=2), flush=True)
    print(f"DONE out={args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
