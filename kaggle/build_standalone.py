#!/usr/bin/env python3
"""Build tri_mind_kaggle_standalone.py: run_kaggle.py + embedded payload.

Payload = harness/correctness.py verbatim + tasks/correctness-hard-v1.json
with reference/reference_solution/spec stripped from every task (the
harness never prompts them, but they must not travel to Kaggle at all).
Provenance hashes of the source files are embedded and printed in the
run manifest, so a Kaggle log can be tied back to exact local sources.
Re-run after any harness/task change; never hand-edit the standalone.
"""
import base64
import gzip
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STRIP = ("reference", "reference_solution", "spec")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def main():
    harness_path = os.path.join(REPO, "harness", "correctness.py")
    tasks_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "tasks", "correctness-hard-v1.json")
    if not os.path.isabs(tasks_path): tasks_path = os.path.join(REPO, tasks_path)
    runner_path = os.path.join(HERE, "run_kaggle.py")
    harness_src = open(harness_path, encoding="utf-8").read()
    tasks_doc = json.load(open(tasks_path, encoding="utf-8"))
    stripped = 0
    for t in tasks_doc["tasks"]:
        for k in STRIP:
            if k in t:
                del t[k]
                stripped += 1
    try:
        commit = subprocess.run(
            ["git", "-C", REPO, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = ""
    payload = {
        "correctness_py": harness_src,
        "tasks": tasks_doc,
        "provenance": {
            "source": "embedded by kaggle/build_standalone.py",
            "repo_commit_at_build": commit or None,
            "correctness_py_sha256": sha256_bytes(harness_src.encode()),
            "tasks_file_sha256_before_strip": sha256_bytes(
                open(tasks_path, "rb").read()),
            "tasks_embedded": len(tasks_doc["tasks"]),
            "splits": {s: sum(1 for t in tasks_doc["tasks"] if t["split"] == s) for s in ("dev", "A", "B")},
            "tasks_file": os.path.basename(tasks_path),
            "stripped_fields_per_task": list(STRIP),
            "stripped_field_count": stripped,
        },
    }
    blob = base64.b64encode(gzip.compress(
        json.dumps(payload).encode("utf-8"), compresslevel=9)).decode()
    runner = open(runner_path, encoding="utf-8").read()
    needle = '_EMBEDDED_B64 = ""'
    assert runner.count(needle) == 1, "payload slot not found exactly once"
    wrapped = "\n".join(blob[i:i + 100] for i in range(0, len(blob), 100))
    standalone = runner.replace(
        needle, '_EMBEDDED_B64 = (\n' + "\n".join(
            f'    "{line}"' for line in wrapped.splitlines()) + "\n)")
    out = os.path.join(HERE, "tri_mind_kaggle_standalone.py")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(standalone)
    # Hygiene gate: no reference solution text may survive into the file
    # in readable form (payload is compressed, so also check the payload).
    assert "reference_solution" not in json.dumps(payload["tasks"])
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")
    print(json.dumps(payload["provenance"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
