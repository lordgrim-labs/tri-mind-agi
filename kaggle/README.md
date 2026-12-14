# Tri-mind correctness real run — Kaggle lane

Feasibility checked 14 Dec 2026 (local commit `6cef610`):

- **Account/hardware:** Kaggle account `omollohzack`; ACCESS_REGISTRY
  verifies free GPU T4 x2 (2× Tesla T4), 12 h sessions, 20 GB
  `/kaggle/working`, internet on by default for new notebooks
  (kaggle.com/docs/notebooks). Weekly GPU hours: registry says
  UNVERIFIED (~30 h commonly quoted) — check `kaggle quota` after auth.
- **Phone verification:** multiple current guides report GPU + internet
  stay greyed out until the account's phone number is verified
  (Settings → Phone verification). Kaggle's own docs don't spell it
  out; treat as likely. This is a browser/account step for Lordgrim.
- **Credentials on this machine: NONE.** No `~/.kaggle/kaggle.json`,
  no `~/.kaggle/access_token`, no `KAGGLE_USERNAME`/`KAGGLE_KEY`/
  `KAGGLE_API_TOKEN` env, no `kaggle` CLI installed. Nothing was
  submitted. No new signup was made.

## Package

| File | What |
|---|---|
| `run_kaggle.py` | Runner: transformers backend (greedy, temp 0, seed 42, real tokenizer counts), arms W/W+Self/W+Tools/W+O, dev 25 → score → A 25 → score → B 25 → score, JSONL logs + scorer reports + manifest |
| `build_standalone.py` | Embeds `harness/correctness.py` verbatim + frozen tasks (reference solutions stripped) into one pushable script, with source SHA-256 provenance |
| `tri_mind_kaggle_standalone.py` | Generated single file Kaggle runs; no dataset/repo needed |
| `kernel-metadata.json` | Private script kernel, GPU `NvidiaTeslaT4`, internet on (HF model download + pip) |

Default model `ibm-granite/granite-4.0-micro` (3B instruct, Granite
family continuity with the 9 Dec policy run), fp16 on one T4 — no
quantization. Note for the paper: dtype differs from the Dell
Q4_K_M device target; the manifest records model/dtype/device/versions.
Override: `MODEL_ID=Qwen/Qwen2.5-Coder-3B-Instruct` (env in script;
for a kernel push, edit `DEFAULT_MODEL` or set via a wrapper — Kaggle
script kernels take no env from the CLI).

Workload shape (arithmetic, not a measurement): 75 tasks × (1 shared
proposal + up to ~4 arm generations) ≈ 300–375 generations of ≤384
tokens. Well inside a 12 h session for a 3B model; the binding
constraint is the weekly GPU quota, not session length.

## Submit (parent/Lordgrim — needs credentials first)

1. Browser (Lordgrim or parent with live browser): kaggle.com →
   Settings → Phone verification (if not done), then Settings → API →
   create token. Either save legacy `kaggle.json` to `~/.kaggle/`
   (chmod 600) or the new token to `~/.kaggle/access_token`.
   Never paste the token into chat/files.
2. `pip install kaggle` (current CLI may also need `six`:
   `pip install kaggle six` if it errors with ModuleNotFoundError).
3. From repo root:
   ```
   python3 kaggle/build_standalone.py        # refresh payload if harness/tasks changed
   kaggle kernels push -p kaggle             # uploads + starts the run
   kaggle kernels status omollohzack/tri-mind-correctness-real-run
   kaggle kernels output omollohzack/tri-mind-correctness-real-run -p /tmp/tri-mind-kaggle-out
   ```
4. Outputs land in `/kaggle/working/tri-mind-out/`: `dev|A|B.jsonl`,
   `*.scores.json`, `*.report.txt`, `manifest.json`. Bring them back
   into the repo under `results/` only as a real run (mock logs never).

## Local validation (done, mock only)

```
python3 kaggle/build_standalone.py
python3 -m py_compile kaggle/run_kaggle.py kaggle/build_standalone.py kaggle/tri_mind_kaggle_standalone.py
python3 kaggle/tri_mind_kaggle_standalone.py --mock --out /tmp/tri-mind-mock
python3 kaggle/run_kaggle.py --mock --out /tmp/tri-mind-mock2
```

Mock = pipeline smoke, labelled mock in every record; never data.
