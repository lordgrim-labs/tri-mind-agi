#!/usr/bin/env python3
"""Execution-verify correctness-hard-v1.json.

Every task's reference solution is executed in a fresh subprocess (with a
timeout) against all of its public + hidden tests. A test passes when:

- the return value equals `expected` exactly (type-sensitive: 1 != True
  != 1.0; dict key order ignored), or within `approx` absolute tolerance
  for numeric leaves when that field is present; or
- the call raises the exception named by `raises`;
- and, when flagged, the arguments are unmutated (`check_no_mutation`)
  and share no nested structure with the result (`check_no_alias`:
  the result is deep-mutated and the arguments must not change).

Usage:  python3 verify_tasks.py [path-to-json] [--timeout SECONDS]
Exit code 0 iff the schema is valid and every reference passes every test.
"""
import collections
import hashlib
import json
import pathlib
import subprocess
import sys

RUNNER = r'''
import copy, json, sys

def strict_eq(a, b, approx=None):
    if approx is not None and isinstance(a, (int, float)) and not isinstance(a, bool) \
            and isinstance(b, (int, float)) and not isinstance(b, bool):
        return abs(a - b) <= approx
    if type(a) is not type(b):
        # int/float cross-compare only under approx (handled above)
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_eq(a[k], b[k], approx) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_eq(x, y, approx) for x, y in zip(a, b))
    return a == b

def deep_mutate(x):
    if isinstance(x, list):
        for v in x:
            deep_mutate(v)
        x.append("__alias_probe__")
    elif isinstance(x, dict):
        for v in list(x.values()):
            deep_mutate(v)
        x["__alias_probe__"] = True

payload = json.load(sys.stdin)
namespace = {}
try:
    exec(payload["reference"], namespace)
    func = namespace[payload["func_name"]]
except Exception as exc:
    print(json.dumps({"fatal": "reference failed to load: %r" % (exc,)}))
    sys.exit(0)

results = []
for idx, test in enumerate(payload["tests"]):
    args = copy.deepcopy(test["args"])
    snapshot = copy.deepcopy(args)
    entry = {"index": idx, "ok": False, "detail": ""}
    try:
        result = func(*args)
    except Exception as exc:
        if test.get("raises") == type(exc).__name__:
            entry["ok"] = True
        else:
            entry["detail"] = "raised %s: %s" % (type(exc).__name__, exc)
        results.append(entry)
        continue
    if "raises" in test:
        entry["detail"] = "expected %s, returned %r" % (test["raises"], result)
        results.append(entry)
        continue
    if not strict_eq(result, test["expected"], test.get("approx")):
        entry["detail"] = "expected %r, got %r" % (test["expected"], result)
        results.append(entry)
        continue
    if test.get("check_no_mutation") and not strict_eq(args, snapshot):
        entry["detail"] = "arguments mutated: %r -> %r" % (snapshot, args)
        results.append(entry)
        continue
    if test.get("check_no_alias"):
        deep_mutate(result)
        if not strict_eq(args, snapshot):
            entry["detail"] = "result aliases arguments"
            results.append(entry)
            continue
    entry["ok"] = True
    results.append(entry)
print(json.dumps({"results": results}))
'''


def schema_errors(doc):
    errors = []
    tasks = doc.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return ["document has no tasks list"]
    ids = [t.get("id") for t in tasks]
    names = [t.get("func_name") for t in tasks]
    if len(set(ids)) != len(ids):
        errors.append("duplicate task ids")
    if len(set(names)) != len(names):
        errors.append("duplicate function names")
    for t in tasks:
        where = t.get("id", "<no id>")
        if t.get("split") not in ("dev", "A", "B"):
            errors.append(f"{where}: bad split {t.get('split')!r}")
        for field in ("prompt", "spec", "signature", "reference", "reference_solution"):
            if not t.get(field):
                errors.append(f"{where}: missing {field}")
        if t.get("reference") != t.get("reference_solution"):
            errors.append(f"{where}: reference != reference_solution")
        if not t.get("signature", "").startswith(f"def {t.get('func_name')}("):
            errors.append(f"{where}: signature does not define func_name")
        for kind in ("public_tests", "hidden_tests"):
            tests = t.get(kind) or []
            if len(tests) < (2 if kind == "public_tests" else 4):
                errors.append(f"{where}: too few {kind} ({len(tests)})")
            for test in tests:
                if "args" not in test or ("expected" in test) == ("raises" in test):
                    errors.append(f"{where}: malformed test {test!r}")
    return errors


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    timeout = 10.0
    for a in argv[1:]:
        if a.startswith("--timeout="):
            timeout = float(a.split("=", 1)[1])
    path = pathlib.Path(args[0]) if args else pathlib.Path(__file__).with_name(
        "correctness-hard-v1.json")
    raw = path.read_bytes()
    doc = json.loads(raw)
    tasks = doc["tasks"]
    print(f"file: {path}")
    print(f"sha256: {hashlib.sha256(raw).hexdigest()}")
    print(f"tasks: {len(tasks)}  splits: {dict(collections.Counter(t['split'] for t in tasks))}")
    print(f"families: {dict(collections.Counter(t['family'] for t in tasks))}")

    errors = schema_errors(doc)
    for e in errors:
        print("SCHEMA ERROR:", e)

    total = passed = 0
    per_split = collections.Counter()
    per_split_pass = collections.Counter()
    failures = []
    for task in tasks:
        tests = task["public_tests"] + task["hidden_tests"]
        payload = json.dumps({
            "reference": task["reference"],
            "func_name": task["func_name"],
            "tests": tests,
        })
        try:
            proc = subprocess.run(
                [sys.executable, "-c", RUNNER], input=payload,
                capture_output=True, text=True, timeout=timeout)
            report = json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            failures.append(f"{task['id']} {task['func_name']}: TIMEOUT after {timeout}s")
            total += len(tests)
            per_split[task["split"]] += len(tests)
            continue
        except (json.JSONDecodeError, ValueError):
            failures.append(
                f"{task['id']} {task['func_name']}: runner crashed: "
                f"{proc.stdout[-300:]} {proc.stderr[-300:]}")
            total += len(tests)
            per_split[task["split"]] += len(tests)
            continue
        if "fatal" in report:
            failures.append(f"{task['id']} {task['func_name']}: {report['fatal']}")
            total += len(tests)
            per_split[task["split"]] += len(tests)
            continue
        for test, result in zip(tests, report["results"]):
            total += 1
            per_split[task["split"]] += 1
            if result["ok"]:
                passed += 1
                per_split_pass[task["split"]] += 1
            else:
                kind = "public" if result["index"] < len(task["public_tests"]) else "hidden"
                failures.append(
                    f"{task['id']} {task['func_name']} [{task['split']}] {kind} "
                    f"test {result['index']}: {result['detail']}")

    for f in failures:
        print("FAIL:", f)
    print(f"tests: {passed}/{total} passed "
          f"(public {sum(len(t['public_tests']) for t in tasks)}, "
          f"hidden {sum(len(t['hidden_tests']) for t in tasks)})")
    for split in ("dev", "A", "B"):
        print(f"  split {split}: {per_split_pass[split]}/{per_split[split]} tests passed")
    ok = not errors and not failures and passed == total
    print("RESULT:", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
