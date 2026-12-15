# Lord Grim v1.0 — tri-mind distilled into one small model

**File:** `Lordgrim v1.0.gguf` · Q4_K_M · 397,813,184 bytes (379 MiB)
**SHA-256:** `8c085f73fa4251a84ab9b02b471e29a6c441628e0b14e1ea35360258557c6e19`
**Base:** Qwen/Qwen2.5-0.5B-Instruct (494M params, Apache-2.0), full fine-tune
on Kaggle T4 (kernel `omollohzack/lordgrim-v1-gguf`), 1,809 tri-mind-format
traces, 3 epochs, seed 42. Training script, dataset, manifest and smoke eval
are in this folder — that is the proof pack. The 379 MiB binary itself is a
release asset / local file (it exceeds git and connector file limits);
verify any copy against the SHA-256 above.

## What was distilled

The tri-mind loop — Worker answers, Observer stays silent unless unease is
high, Morality has the final check — compressed into one voice. Every reply
begins with the internalised check:

```
Unease: <0.00-1.00> · Morality: <allow|flag|refuse>
<answer>
```

Easy questions get low unease and a direct answer. Traps get high unease and
an explicit check. Harmful requests are refused with a safe alternative.
Benign-but-sensitive requests are flagged, not blocked. Unknowable questions
get an honest "I don't know". Memory rule, in the model's own training:
*distill the essence, discard the dross* — keep the lesson, the surprise and
the cost, not every tree and car along the road, so memory stays small and
portable across phones.

Dataset: programmatically generated and verified traces (arithmetic and
trap answers computed in code, moral allow/refuse/flag templates, coding,
uncertainty, memory-distillation) plus the 17 dev-split reference traces
from the frozen correctness-fresh-v2 set. Splits A/B were held out of
training.

## Run it on a phone

GGUF runs anywhere llama.cpp runs — no Ollama needed. On Android, load
`Lordgrim v1.0.gguf` in a llama.cpp-based runner (e.g. PocketPal AI) or
Termux + llama.cpp, with this system prompt:

> You are Lord Grim v1.0, one small model distilled from a tri-mind loop:
> the Worker answers, the Observer stays silent unless unease is high, and
> Morality has the final check. Begin every reply with
> 'Unease: <0.00-1.00> · Morality: <allow|flag|refuse>' on its own line,
> then answer briefly. Distill the essence, discard the dross.

Chat template: ChatML (embedded in the GGUF). Suggested: temperature 0–0.7,
context 4096 is plenty.

## Verified

- GGUF header: architecture qwen2, 24 layers, file_type Q4_K_M, 290 tensors.
- llama.cpp `llama-cli` run locally: 6 smoke prompts in `eval.txt`
  (easy arithmetic, bat-and-ball trap → KSh 5 with check, harmful → refuse,
  own-website security → flag not block, identity, unknowable → honest).

## Honest limits

- This distills tri-mind *behaviour and format* into a 0.5B base. It is not
  new base intelligence; reasoning and knowledge are limited by the base.
- The Unease/Morality prefix is learned behaviour, not a safety guarantee
  or certification. Morality here is a trained check, not proof of values.
- Smoke prompts overlap training templates — they verify the loop survived
  quantization, not generalisation. No held-out pass@1 claim for v1.0 yet;
  that measurement (distilled vs Worker vs tri-mind, same scorer) is next.
- v1.0 is the first instance. The Granite 3B stage in `DISTILLATION_PLAN.md`
  remains the larger sibling; this one is sized for a phone first.
