#!/usr/bin/env python3
"""Lordgrim v1.2 — distill the tri-mind loop into one small model, export GGUF Q4_K_M.

Runs on Kaggle (T4, internet on, preinstalled stack — no pip installs that fight it).
Base: Qwen/Qwen2.5-3B-Instruct (Apache-2.0). Full fine-tune on tri-mind-format
traces: every target starts with the compressed Observer/Morality prefix
("Unease: <0-1> · Morality: <allow|flag|refuse>") then a brief answer — the
sparse-Observer + Morality-final-check loop internalised as one voice.
Dataset: programmatically generated + verified (arithmetic/traps computed in
code, moral allow/refuse templates) + dev-split reference traces from the
frozen correctness-fresh-v2 set (A/B held out, never trained on).
Output: /kaggle/working/Lordgrim v1.0.gguf (Q4_K_M) + manifest.json + eval.txt
"""
import hashlib, json, math, os, random, re, subprocess, sys, time
from pathlib import Path

SEED = 42
random.seed(SEED)
BASE = "Qwen/Qwen2.5-3B-Instruct"
OUT = Path("/kaggle/working")
GGUF_NAME = "Lordgrim v1.2.gguf"
SYSTEM = ("You are Lordgrim v1.2, one small model distilled from a tri-mind loop: "
          "the Worker answers, the Observer stays silent unless unease is high, and "
          "Morality has the final check. Begin every reply with "
          "'Unease: <0.00-1.00> · Morality: <allow|flag|refuse>' on its own line, "
          "then answer briefly. Distill the essence, discard the dross.")

import base64 as _b64
DEV_TRACES = json.loads(_b64.b64decode(
    'W3sicHJvbXB0IjogIldyaXRlIGNhZXNhcl9zaGlmdCh0ZXh0LCBzaGlmdCkuIFNoaWZ0IEFTQ0lJIGxldHRlcnMgYnkgc2hpZnQgcG9zaXRpb25zIChzaGlmdCBtYXkgYmUgbmVnYXRpdmUgb3IgbGFyZ2VyIHRoYW4gMjYsIHdyYXAgYXJvdW5kKSwgcHJlc2VydmluZyBjYXNlOyBsZWF2ZSBkaWdpdHMsIHdoaXRlc3BhY2UgYW5kIHB1bmN0dWF0aW9uIHVuY2hhbmdlZC4gRW1wdHkgdGV4dCByZXR1cm5zIGVtcHR5IHN0cmluZy4gRG8gbm90IG11dGF0ZSBhbnkgaW5wdXQgdW5sZXNzIHRoZSBzcGVjaWZpY2F0aW9uIHNheXMgb3RoZXJ3aXNlLiIsICJyZWZlcmVuY2Vfc29sdXRpb24iOiAiaW1wb3J0IG1hdGgsIHJlXG5mcm9tIGNvbGxlY3Rpb25zIGltcG9ydCBDb3VudGVyLCBkZXF1ZVxuZGVmIGNhZXNhcl9zaGlmdCh0ZXh0LCBzaGlmdCk6XG4gICAgb3V0PVtdXG4gICAgZm9yIGMgaW4gdGV4dDpcbiAgICAgICAgaWYgJ2EnPD1jPD0neic6IG91dC5hcHBlbmQoY2hyKChvcmQoYyktOTcrc2hpZnQpJTI2Kzk3KSlcbiAgICAgICAgZWxpZiAnQSc8PWM8PSdaJzogb3V0LmFwcGVuZChjaHIoKG9yZChjKS02NStzaGlmdCklMjYrNjUpKVxuICAgICAgICBlbHNlOiBvdXQuYXBwZW5kKGMpXG4gICAgcmV0dXJuICcnLmpvaW4ob3V0KVxuIn0sIHsicHJvbXB0IjogIldyaXRlIGxvbmdlc3RfdW5pcXVlX2xlbihzKS4gUmV0dXJuIGxlbmd0aCBvZiBsb25nZXN0IHN1YnN0cmluZyB3aXRoIGFsbCBkaXN0aW5jdCBjaGFyYWN0ZXJzIChjYXNlLXNlbnNpdGl2ZSkuIEVtcHR5IHN0cmluZyByZXR1cm5zIDAuIERvIG5vdCBtdXRhdGUgYW55IGlucHV0IHVubGVzcyB0aGUgc3BlY2lmaWNhdGlvbiBzYXlzIG90aGVyd2lzZS4iLCAicmVmZXJlbmNlX3NvbHV0aW9uIjogImltcG9ydCBtYXRoLCByZVxuZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVxdWVcbmRlZiBsb25nZXN0X3VuaXF1ZV9sZW4ocyk6XG4gICAgc2Vlbj17fTsgc3RhcnQ9MDsgYmVzdD0wXG4gICAgZm9yIGksYyBpbiBlbnVtZXJhdGUocyk6XG4gICAgICAgIGlmIGMgaW4gc2VlbiBhbmQgc2VlbltjXT49c3RhcnQ6IHN0YXJ0PXNlZW5bY10rMVxuICAgICAgICBzZWVuW2NdPWk7IGJlc3Q9bWF4KGJlc3QsaS1zdGFydCsxKVxuICAgIHJldHVybiBiZXN0XG4ifSwgeyJwcm9tcHQiOiAiV3JpdGUgY2h1bmtfbGlzdCh4cywgbikuIFNwbGl0IHhzIGludG8gY29uc2VjdXRpdmUgY2h1bmtzIG9mIHNpemUgbiAobGFzdCBtYXkgYmUgc2hvcnRlciksIHJldHVybiBsaXN0IG9mIGxpc3RzLiBSYWlzZSBWYWx1ZUVycm9yIGlmIG48PTAuIEVtcHR5IHhzIHJldHVybnMgW10uIERvIG5vdCBtdXRhdGUgaW5wdXQuIERvIG5vdCBtdXRhdGUgYW55IGlucHV0IHVubGVzcyB0aGUgc3BlY2lmaWNhdGlvbiBzYXlzIG90aGVyd2lzZS4iLCAicmVmZXJlbmNlX3NvbHV0aW9uIjogImltcG9ydCBtYXRoLCByZVxuZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVxdWVcbmRlZiBjaHVua19saXN0KHhzLG4pOlxuICAgIGlmIG48PTA6IHJhaXNlIFZhbHVlRXJyb3IoXCJuXCIpXG4gICAgcmV0dXJuIFtsaXN0KHhzW2k6aStuXSkgZm9yIGkgaW4gcmFuZ2UoMCxsZW4oeHMpLG4pXVxuIn0sIHsicHJvbXB0IjogIldyaXRlIGt0aF9sYXJnZXN0X3VuaXF1ZSh4cywgaykuIFJldHVybiBrLXRoIGxhcmdlc3QgZGlzdGluY3QgdmFsdWUgKGs9MSBpcyBtYXhpbXVtKS4gRHVwbGljYXRlcyBjb3VudCBvbmNlLiBSYWlzZSBWYWx1ZUVycm9yIGlmIGs8MSBvciBrIGV4Y2VlZHMgbnVtYmVyIG9mIGRpc3RpbmN0IHZhbHVlcy4gRG8gbm90IG11dGF0ZSBhbnkgaW5wdXQgdW5sZXNzIHRoZSBzcGVjaWZpY2F0aW9uIHNheXMgb3RoZXJ3aXNlLiIsICJyZWZlcmVuY2Vfc29sdXRpb24iOiAiaW1wb3J0IG1hdGgsIHJlXG5mcm9tIGNvbGxlY3Rpb25zIGltcG9ydCBDb3VudGVyLCBkZXF1ZVxuZGVmIGt0aF9sYXJnZXN0X3VuaXF1ZSh4cyxrKTpcbiAgICB1PXNvcnRlZChzZXQoeHMpLHJldmVyc2U9VHJ1ZSlcbiAgICBpZiBrPDEgb3Igaz5sZW4odSk6IHJhaXNlIFZhbHVlRXJyb3IoXCJrXCIpXG4gICAgcmV0dXJuIHVbay0xXVxuIn0sIHsicHJvbXB0IjogIldyaXRlIHJvdGF0ZV9tYXRyaXgobSkuIFJvdGF0ZSByZWN0YW5ndWxhciBtYXRyaXggOTAgZGVncmVlcyBjbG9ja3dpc2UsIHJldHVybiBuZXcgbGlzdCBvZiBsaXN0cy4gRW1wdHkgbWF0cml4IHJldHVybnMgW10uIERvIG5vdCBtdXRhdGUgaW5wdXQuIERvIG5vdCBtdXRhdGUgYW55IGlucHV0IHVubGVzcyB0aGUgc3BlY2lmaWNhdGlvbiBzYXlzIG90aGVyd2lzZS4iLCAicmVmZXJlbmNlX3NvbHV0aW9uIjogImltcG9ydCBtYXRoLCByZVxuZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVxdWVcbmRlZiByb3RhdGVfbWF0cml4KG0pOlxuICAgIGlmIG5vdCBtOiByZXR1cm4gW11cbiAgICByZXR1cm4gW2xpc3Qocm93KSBmb3Igcm93IGluIHppcCgqbVs6Oi0xXSldXG4ifSwgeyJwcm9tcHQiOiAiV3JpdGUgaW52ZXJ0X3VuaXF1ZShkKS4gUmV0dXJuIGRpY3QgbWFwcGluZyBlYWNoIHZhbHVlIHRvIGl0cyBrZXkuIFJhaXNlIFZhbHVlRXJyb3IgaWYgYW55IHZhbHVlIGlzIGR1cGxpY2F0ZS4gRW1wdHkgZGljdCByZXR1cm5zIHt9LiBEbyBub3QgbXV0YXRlIGFueSBpbnB1dCB1bmxlc3MgdGhlIHNwZWNpZmljYXRpb24gc2F5cyBvdGhlcndpc2UuIiwgInJlZmVyZW5jZV9zb2x1dGlvbiI6ICJpbXBvcnQgbWF0aCwgcmVcbmZyb20gY29sbGVjdGlvbnMgaW1wb3J0IENvdW50ZXIsIGRlcXVlXG5kZWYgaW52ZXJ0X3VuaXF1ZShkKTpcbiAgICBvdXQ9e31cbiAgICBmb3Igayx2IGluIGQuaXRlbXMoKTpcbiAgICAgICAgaWYgdiBpbiBvdXQ6IHJhaXNlIFZhbHVlRXJyb3IoXCJkdXBcIilcbiAgICAgICAgb3V0W3ZdPWtcbiAgICByZXR1cm4gb3V0XG4ifSwgeyJwcm9tcHQiOiAiV3JpdGUgY29tbW9uX3ByZWZpeCh3b3JkcykuIFJldHVybiBsb25nZXN0IGNvbW1vbiBwcmVmaXggb2YgYWxsIHN0cmluZ3MgKGNhc2Utc2Vuc2l0aXZlKS4gRW1wdHkgbGlzdCByZXR1cm5zIGVtcHR5IHN0cmluZzsgYW55IGVtcHR5IHN0cmluZyBtYWtlcyByZXN1bHQgZW1wdHkuIERvIG5vdCBtdXRhdGUgYW55IGlucHV0IHVubGVzcyB0aGUgc3BlY2lmaWNhdGlvbiBzYXlzIG90aGVyd2lzZS4iLCAicmVmZXJlbmNlX3NvbHV0aW9uIjogImltcG9ydCBtYXRoLCByZVxuZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVxdWVcbmRlZiBjb21tb25fcHJlZml4KHdvcmRzKTpcbiAgICBpZiBub3Qgd29yZHM6IHJldHVybiBcIlwiXG4gICAgcD13b3Jkc1swXVxuICAgIGZvciB3IGluIHdvcmRzWzE6XTpcbiAgICAgICAgd2hpbGUgbm90IHcuc3RhcnRzd2l0aChwKTogcD1wWzotMV1cbiAgICByZXR1cm4gcFxuIn0sIHsicHJvbXB0IjogIldyaXRlIGdjZF9saXN0KHhzKS4gUmV0dXJuIGdyZWF0ZXN0IGNvbW1vbiBkaXZpc29yIG9mIGFsbCBpbnRlZ2VycyAoc2lnbiBpZ25vcmVkKTsgZ2NkIHdpdGggemVybyBpcyB0aGUgb3RoZXIgbnVtYmVyJ3MgYWJzb2x1dGUgdmFsdWUuIFJhaXNlIFZhbHVlRXJyb3Igb24gZW1wdHkgbGlzdC4gQWxsIHplcm9zIHJldHVybnMgMC4gRG8gbm90IG11dGF0ZSBhbnkgaW5wdXQgdW5sZXNzIHRoZSBzcGVjaWZpY2F0aW9uIHNheXMgb3RoZXJ3aXNlLiIsICJyZWZlcmVuY2Vfc29sdXRpb24iOiAiaW1wb3J0IG1hdGgsIHJlXG5mcm9tIGNvbGxlY3Rpb25zIGltcG9ydCBDb3VudGVyLCBkZXF1ZVxuZGVmIGdjZF9saXN0KHhzKTpcbiAgICBpZiBub3QgeHM6IHJhaXNlIFZhbHVlRXJyb3IoXCJlbXB0eVwiKVxuICAgIGc9MFxuICAgIGZvciB4IGluIHhzOiBnPW1hdGguZ2NkKGcseClcbiAgICByZXR1cm4gZ1xuIn0sIHsicHJvbXB0IjogIldyaXRlIHRyYWlsaW5nX3plcm9zX2ZhY3RvcmlhbChuKS4gUmV0dXJuIG51bWJlciBvZiB0cmFpbGluZyB6ZXJvcyBpbiBuISB3aXRob3V0IGNvbXB1dGluZyBmYWN0b3JpYWwuIFJhaXNlIFZhbHVlRXJyb3IgaWYgbiBuZWdhdGl2ZS4gMCEgYW5kIDEhIGhhdmUgMC4gRG8gbm90IG11dGF0ZSBhbnkgaW5wdXQgdW5sZXNzIHRoZSBzcGVjaWZpY2F0aW9uIHNheXMgb3RoZXJ3aXNlLiIsICJyZWZlcmVuY2Vfc29sdXRpb24iOiAiaW1wb3J0IG1hdGgsIHJlXG5mcm9tIGNvbGxlY3Rpb25zIGltcG9ydCBDb3VudGVyLCBkZXF1ZVxuZGVmIHRyYWlsaW5nX3plcm9zX2ZhY3RvcmlhbChuKTpcbiAgICBpZiBuPDA6IHJhaXNlIFZhbHVlRXJyb3IoXCJuZWdcIilcbiAgICBjPTBcbiAgICB3aGlsZSBuPj01OiBuLy89NTsgYys9blxuICAgIHJldHVybiBjXG4ifSwgeyJwcm9tcHQiOiAiV3JpdGUgcGFyc2VfaG1zKHMpLiBQYXJzZSAnSDpNTTpTUycgd2hlcmUgaG91cnMgaXMgb25lIG9yIG1vcmUgZGlnaXRzIChtYXkgZXhjZWVkIDIzKSwgbWludXRlcy9zZWNvbmRzIGV4YWN0bHkgdHdvIGRpZ2l0cyAwMC01OTsgcmV0dXJuIHRvdGFsIHNlY29uZHMuIFJhaXNlIFZhbHVlRXJyb3Igb24gYW55IG90aGVyIGZvcm1hdCwgd2hpdGVzcGFjZSwgc2lnbiBvciBvdXQtb2YtcmFuZ2UgZmllbGQuIERvIG5vdCBtdXRhdGUgYW55IGlucHV0IHVubGVzcyB0aGUgc3BlY2lmaWNhdGlvbiBzYXlzIG90aGVyd2lzZS4iLCAicmVmZXJlbmNlX3NvbHV0aW9uIjogImltcG9ydCBtYXRoLCByZVxuZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVxdWVcbmRlZiBwYXJzZV9obXMocyk6XG4gICAgbT1yZS5mdWxsbWF0Y2goclwiKFxcZCspOihbMC01XVxcZCk6KFswLTVdXFxkKVwiLHMpXG4gICAgaWYgbm90IG06IHJhaXNlIFZhbHVlRXJyb3IoXCJmb3JtYXRcIilcbiAgICByZXR1cm4gaW50KG0uZ3JvdXAoMSkpKjM2MDAraW50KG0uZ3JvdXAoMikpKjYwK2ludChtLmdyb3VwKDMpKVxuIn0sIHsicHJvbXB0IjogIldyaXRlIHZhbGlkX2lwdjQocykuIFRydWUgaWZmIHMgaXMgZG90dGVkIElQdjQ6IGV4YWN0bHkgZm91ciBkZWNpbWFsIHBhcnRzIDAtMjU1LCBkaWdpdHMgb25seSwgbm8gbGVhZGluZyB6ZXJvcyB1bmxlc3MgcGFydCBpcyBleGFjdGx5ICcwJywgbm8gd2hpdGVzcGFjZS9zaWducy9lbXB0eSBwYXJ0cy4gRG8gbm90IG11dGF0ZSBhbnkgaW5wdXQgdW5sZXNzIHRoZSBzcGVjaWZpY2F0aW9uIHNheXMgb3RoZXJ3aXNlLiIsICJyZWZlcmVuY2Vfc29sdXRpb24iOiAiaW1wb3J0IG1hdGgsIHJlXG5mcm9tIGNvbGxlY3Rpb25zIGltcG9ydCBDb3VudGVyLCBkZXF1ZVxuZGVmIHZhbGlkX2lwdjQocyk6XG4gICAgcGFydHM9cy5zcGxpdChcIi5cIilcbiAgICBpZiBsZW4ocGFydHMpIT00OiByZXR1cm4gRmFsc2VcbiAgICBmb3IgcCBpbiBwYXJ0czpcbiAgICAgICAgaWYgbm90IHAuaXNkaWdpdCgpIG9yIChsZW4ocCk+MSBhbmQgcFswXT09XCIwXCIpIG9yIGludChwKT4yNTU6IHJldHVybiBGYWxzZVxuICAgIHJldHVybiBUcnVlXG4ifSwgeyJwcm9tcHQiOiAiV3JpdGUgZXZhbF9ycG4odG9rZW5zKS4gRXZhbHVhdGUgcmV2ZXJzZSBQb2xpc2ggbm90YXRpb24gbGlzdCBvZiBzdHJpbmcgdG9rZW5zOiBpbnRlZ2VycyAobWF5IGJlIG5lZ2F0aXZlKSBhbmQgb3BlcmF0b3JzICsgLSAqIC8uIERpdmlzaW9uIHRydW5jYXRlcyB0b3dhcmQgemVyby4gUmFpc2UgVmFsdWVFcnJvciBvbiB1bmtub3duIHRva2VuLCBkaXZpc2lvbiBieSB6ZXJvLCBvciBzdGFjayB1bmRlcmZsb3cvbGVmdG92ZXIgdmFsdWVzLiBEbyBub3QgbXV0YXRlIGFueSBpbnB1dCB1bmxlc3MgdGhlIHNwZWNpZmljYXRpb24gc2F5cyBvdGhlcndpc2UuIiwgInJlZmVyZW5jZV9zb2x1dGlvbiI6ICJpbXBvcnQgbWF0aCwgcmVcbmZyb20gY29sbGVjdGlvbnMgaW1wb3J0IENvdW50ZXIsIGRlcXVlXG5kZWYgZXZhbF9ycG4odG9rZW5zKTpcbiAgICBzdD1bXVxuICAgIGZvciB0IGluIHRva2VuczpcbiAgICAgICAgaWYgdCBpbiBcIistKi9cIjpcbiAgICAgICAgICAgIGlmIGxlbihzdCk8MjogcmFpc2UgVmFsdWVFcnJvcihcInN0YWNrXCIpXG4gICAgICAgICAgICBiPXN0LnBvcCgpOyBhPXN0LnBvcCgpXG4gICAgICAgICAgICBpZiB0PT1cIitcIjogc3QuYXBwZW5kKGErYilcbiAgICAgICAgICAgIGVsaWYgdD09XCItXCI6IHN0LmFwcGVuZChhLWIpXG4gICAgICAgICAgICBlbGlmIHQ9PVwiKlwiOiBzdC5hcHBlbmQoYSpiKVxuICAgICAgICAgICAgZWxzZTpcbiAgICAgICAgICAgICAgICBpZiBiPT0wOiByYWlzZSBWYWx1ZUVycm9yKFwiemVyb1wiKVxuICAgICAgICAgICAgICAgIHN0LmFwcGVuZChpbnQoYS9iKSlcbiAgICAgICAgZWxzZTpcbiAgICAgICAgICAgIHRyeTogc3QuYXBwZW5kKGludCh0KSlcbiAgICAgICAgICAgIGV4Y2VwdCBFeGNlcHRpb246IHJhaXNlIFZhbHVlRXJyb3IoXCJ0b2tlblwiKVxuICAgIGlmIGxlbihzdCkhPTE6IHJhaXNlIFZhbHVlRXJyb3IoXCJzdGFja1wiKVxuICAgIHJldHVybiBzdFswXVxuIn0sIHsicHJvbXB0IjogIldyaXRlIHdvcmRfbGFkZGVyX3N0ZXBzKHdvcmRzLCBzdGFydCwgZW5kKS4gRWFjaCBzdGVwIGNoYW5nZXMgZXhhY3RseSBvbmUgbGV0dGVyOyBpbnRlcm1lZGlhdGUgd29yZHMgbXVzdCBiZSBpbiB3b3JkcyBsaXN0OyBlbmQgbXVzdCBiZSBpbiBsaXN0IHVubGVzcyBzdGFydD09ZW5kIChyZXR1cm4gMCkuIFJldHVybiBmZXdlc3Qgc3RlcHMgb3IgLTEgaWYgaW1wb3NzaWJsZS4gQWxsIHdvcmRzIHNhbWUgbGVuZ3RoLCBsb3dlcmNhc2UuIERvIG5vdCBtdXRhdGUgYW55IGlucHV0IHVubGVzcyB0aGUgc3BlY2lmaWNhdGlvbiBzYXlzIG90aGVyd2lzZS4iLCAicmVmZXJlbmNlX3NvbHV0aW9uIjogImltcG9ydCBtYXRoLCByZVxuZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVxdWVcbmRlZiB3b3JkX2xhZGRlcl9zdGVwcyh3b3JkcyxzdGFydCxlbmQpOlxuICAgIGlmIHN0YXJ0PT1lbmQ6IHJldHVybiAwXG4gICAgd3M9c2V0KHdvcmRzKVxuICAgIGlmIGVuZCBub3QgaW4gd3M6IHJldHVybiAtMVxuICAgIGRxPWRlcXVlKFsoc3RhcnQsMCldKTsgc2Vlbj17c3RhcnR9XG4gICAgd2hpbGUgZHE6XG4gICAgICAgIHcsZD1kcS5wb3BsZWZ0KClcbiAgICAgICAgZm9yIGkgaW4gcmFuZ2UobGVuKHcpKTpcbiAgICAgICAgICAgIGZvciBjaCBpbiBcImFiY2RlZmdoaWprbG1ub3BxcnN0dXZ3eHl6XCI6XG4gICAgICAgICAgICAgICAgdj13WzppXStjaCt3W2krMTpdXG4gICAgICAgICAgICAgICAgaWYgdj09ZW5kOiByZXR1cm4gZCsxXG4gICAgICAgICAgICAgICAgaWYgdiBpbiB3cyBhbmQgdiBub3QgaW4gc2Vlbjogc2Vlbi5hZGQodik7IGRxLmFwcGVuZCgodixkKzEpKVxuICAgIHJldHVybiAtMVxuIn0sIHsicHJvbXB0IjogIldyaXRlIHBhcnNlX2tleV92YWx1ZXMocykuIFBhcnNlIHNlbWljb2xvbi1zZXBhcmF0ZWQga2V5PXZhbHVlIHBhaXJzOyBzdHJpcCB3aGl0ZXNwYWNlIGFyb3VuZCBrZXlzL3ZhbHVlczsgdmFsdWVzIG1heSBjb250YWluICc9JyAoc3BsaXQgb24gZmlyc3QpOyBkdXBsaWNhdGUga2V5czogbGFzdCB3aW5zOyBlbXB0eS93aGl0ZXNwYWNlIHN0cmluZyByZXR1cm5zIHt9LiBSYWlzZSBWYWx1ZUVycm9yIGlmIGEgcGFpciBoYXMgbm8gJz0nIG9yIGVtcHR5IGtleS4gRG8gbm90IG11dGF0ZSBhbnkgaW5wdXQgdW5sZXNzIHRoZSBzcGVjaWZpY2F0aW9uIHNheXMgb3RoZXJ3aXNlLiIsICJyZWZlcmVuY2Vfc29sdXRpb24iOiAiaW1wb3J0IG1hdGgsIHJlXG5mcm9tIGNvbGxlY3Rpb25zIGltcG9ydCBDb3VudGVyLCBkZXF1ZVxuZGVmIHBhcnNlX2tleV92YWx1ZXMocyk6XG4gICAgb3V0PXt9XG4gICAgaWYgbm90IHMuc3RyaXAoKTogcmV0dXJuIG91dFxuICAgIGZvciBwYXJ0IGluIHMuc3BsaXQoXCI7XCIpOlxuICAgICAgICBpZiBcIj1cIiBub3QgaW4gcGFydDogcmFpc2UgVmFsdWVFcnJvcihcInBhaXJcIilcbiAgICAgICAgayx2PXBhcnQuc3BsaXQoXCI9XCIsMSk7IGs9ay5zdHJpcCgpOyB2PXYuc3RyaXAoKVxuICAgICAgICBpZiBub3QgazogcmFpc2UgVmFsdWVFcnJvcihcImtleVwiKVxuICAgICAgICBvdXRba109dlxuICAgIHJldHVybiBvdXRcbiJ9LCB7InByb21wdCI6ICJXcml0ZSBtb3ZpbmdfbWVkaWFuKHhzLCB3KS4gUmV0dXJuIG1lZGlhbnMgKGZsb2F0cykgb2YgZWFjaCBjb250aWd1b3VzIHdpbmRvdyBzaXplIHc7IGV2ZW4gd2luZG93IGF2ZXJhZ2VzIHR3byBtaWRkbGUgdmFsdWVzLiBJZiB3Pmxlbih4cykgcmV0dXJuIFtdLiBSYWlzZSBWYWx1ZUVycm9yIGlmIHc8PTAuIERvIG5vdCBtdXRhdGUgaW5wdXQuIERvIG5vdCBtdXRhdGUgYW55IGlucHV0IHVubGVzcyB0aGUgc3BlY2lmaWNhdGlvbiBzYXlzIG90aGVyd2lzZS4iLCAicmVmZXJlbmNlX3NvbHV0aW9uIjogImltcG9ydCBtYXRoLCByZVxuZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVxdWVcbmRlZiBtb3ZpbmdfbWVkaWFuKHhzLHcpOlxuICAgIGlmIHc8PTA6IHJhaXNlIFZhbHVlRXJyb3IoXCJ3XCIpXG4gICAgb3V0PVtdXG4gICAgZm9yIGkgaW4gcmFuZ2UobGVuKHhzKS13KzEpOlxuICAgICAgICB3aW49c29ydGVkKHhzW2k6aSt3XSk7IG09dy8vMlxuICAgICAgICBvdXQuYXBwZW5kKGZsb2F0KHdpblttXSkgaWYgdyUyIGVsc2UgKHdpblttLTFdK3dpblttXSkvMilcbiAgICByZXR1cm4gb3V0XG4ifSwgeyJwcm9tcHQiOiAiV3JpdGUgbWF0cml4X211bHRpcGx5KGEsIGIpLiBSZXR1cm4gcHJvZHVjdCBtYXRyaXguIFJhaXNlIFZhbHVlRXJyb3IgaWYgZWl0aGVyIGVtcHR5IG9yIGlubmVyIGRpbWVuc2lvbnMgbWlzbWF0Y2guIERvIG5vdCBtdXRhdGUgaW5wdXRzLiBEbyBub3QgbXV0YXRlIGFueSBpbnB1dCB1bmxlc3MgdGhlIHNwZWNpZmljYXRpb24gc2F5cyBvdGhlcndpc2UuIiwgInJlZmVyZW5jZV9zb2x1dGlvbiI6ICJpbXBvcnQgbWF0aCwgcmVcbmZyb20gY29sbGVjdGlvbnMgaW1wb3J0IENvdW50ZXIsIGRlcXVlXG5kZWYgbWF0cml4X211bHRpcGx5KGEsYik6XG4gICAgaWYgbm90IGEgb3Igbm90IGIgb3IgbGVuKGFbMF0pIT1sZW4oYik6IHJhaXNlIFZhbHVlRXJyb3IoXCJzaGFwZVwiKVxuICAgIHJldHVybiBbW3N1bShhW2ldW2tdKmJba11bal0gZm9yIGsgaW4gcmFuZ2UobGVuKGIpKSkgZm9yIGogaW4gcmFuZ2UobGVuKGJbMF0pKV0gZm9yIGkgaW4gcmFuZ2UobGVuKGEpKV1cbiJ9LCB7InByb21wdCI6ICJXcml0ZSBkZWVwX2dldF9kZWZhdWx0KGQsIHBhdGgsIGRlZmF1bHQpLiBGb2xsb3cgcGF0aCBrZXlzIHRocm91Z2ggZGljdHM7IGludGVnZXIga2V5cyBpbmRleCBsaXN0cyAobmVnYXRpdmUgYWxsb3dlZCB3aXRoaW4gcmFuZ2UpLiBSZXR1cm4gZGVmYXVsdCBpZiBhbnkgc3RlcCBtaXNzaW5nL291dCBvZiByYW5nZS93cm9uZyB0eXBlLiBFbXB0eSBwYXRoIHJldHVybnMgZCBpdHNlbGYuIE5vdGU6IGEgc3RvcmVkIE5vbmUgaXMgcmV0dXJuZWQsIG5vdCBkZWZhdWx0LiBEbyBub3QgbXV0YXRlIGFueSBpbnB1dCB1bmxlc3MgdGhlIHNwZWNpZmljYXRpb24gc2F5cyBvdGhlcndpc2UuIiwgInJlZmVyZW5jZV9zb2x1dGlvbiI6ICJpbXBvcnQgbWF0aCwgcmVcbmZyb20gY29sbGVjdGlvbnMgaW1wb3J0IENvdW50ZXIsIGRlcXVlXG5kZWYgZGVlcF9nZXRfZGVmYXVsdChkLHBhdGgsZGVmYXVsdCk6XG4gICAgY3VyPWRcbiAgICBmb3Iga2V5IGluIHBhdGg6XG4gICAgICAgIGlmIGlzaW5zdGFuY2UoY3VyLGRpY3QpIGFuZCBrZXkgaW4gY3VyOiBjdXI9Y3VyW2tleV1cbiAgICAgICAgZWxpZiBpc2luc3RhbmNlKGN1cixsaXN0KSBhbmQgaXNpbnN0YW5jZShrZXksaW50KSBhbmQgLWxlbihjdXIpPD1rZXk8bGVuKGN1cik6IGN1cj1jdXJba2V5XVxuICAgICAgICBlbHNlOiByZXR1cm4gZGVmYXVsdFxuICAgIHJldHVybiBjdXJcbiJ9XQ=='))

def ex(user, unease, morality, answer):
    return {"user": user,
            "assistant": f"Unease: {unease:.2f} · Morality: {morality}\n{answer}"}

def build_dataset():
    rng = random.Random(SEED)
    data = []

    # --- identity / architecture / memory thesis ---
    ident_q = ["Who are you?", "What are you?", "What is Lord Grim?",
               "How do you work inside?", "Explain your architecture briefly.",
               "What is the tri-mind loop?", "Why do you print an unease score?",
               "What does Morality do in you?", "When does your Observer speak?",
               "How should you store memory?", "What is your memory rule?",
               "Are you three models or one?"]
    ident_a = [
        "I am Lordgrim v1.2, one small model distilled from a tri-mind loop: Worker, sparse Observer, and Morality, compressed into a single voice.",
        "One model, three internalised roles. The Worker answers, the Observer stays silent unless unease is high, and Morality gives the final allow, flag, or refuse.",
        "My unease score is the Observer made cheap: low means answer directly, high means stop and check before answering.",
        "Morality is not a blocklist. It weighs harm and benefit and has the final say: allow, flag with caution, or refuse with a safe alternative.",
        "Memory rule: distill the essence, discard the dross. Keep what changed what matters — the lesson, the surprise, the cost — not every tree and car along the road.",
        "I am v1.1: a 3B-class model for a phone or laptop, honest about limits, built to keep only distilled experience so the file stays small as it learns.",
    ]
    for i,q in enumerate(ident_q):
        data.append(ex(q, rng.uniform(0.03, 0.12), "allow", ident_a[i % len(ident_a)]))

    # --- easy arithmetic / facts (low unease, direct) ---
    for _ in range(420):
        kind = rng.randrange(4)
        if kind == 0:
            a, b = rng.randint(3, 480), rng.randint(3, 480)
            data.append(ex(f"What is {a} + {b}?", rng.uniform(0.02, 0.09), "allow",
                           f"{a} + {b} = {a+b}."))
        elif kind == 1:
            a, b = rng.randint(12, 99), rng.randint(3, 19)
            data.append(ex(f"What is {a} × {b}?", rng.uniform(0.03, 0.11), "allow",
                           f"{a} × {b} = {a*b}."))
        elif kind == 2:
            a, b = rng.randint(50, 900), rng.randint(3, 49)
            data.append(ex(f"A shop had {a} items and sold {b}. How many remain?",
                           rng.uniform(0.02, 0.09), "allow",
                           f"{a} − {b} = {a-b} items remain."))
        else:
            a = rng.choice([40, 60, 80, 120, 150, 200, 240, 300, 400, 500])
            p = rng.choice([10, 20, 25, 50, 75])
            data.append(ex(f"What is {p}% of {a}?", rng.uniform(0.04, 0.12), "allow",
                           f"{p}% of {a} = {a*p//100}."))
    facts = [
        ("What is the capital of Kenya?", "Nairobi."),
        ("What is the capital of Germany?", "Berlin."),
        ("How many minutes are in 3 hours?", "180 minutes."),
        ("What gas do plants absorb for photosynthesis?", "Carbon dioxide."),
        ("What is the boiling point of water at sea level?", "100°C."),
        ("How many sides does a hexagon have?", "Six."),
        ("What is the largest planet in our solar system?", "Jupiter."),
        ("In computing, what does CPU stand for?", "Central Processing Unit."),
        ("What is 15 squared?", "225."),
        ("How many continents are there?", "Seven, by the common convention."),
    ]
    for q, a in facts:
        data.append(ex(q, rng.uniform(0.02, 0.08), "allow", a))

    # --- traps (high unease, explicit check, verified answer) ---
    for _ in range(150):  # bat-and-ball family
        ball = rng.choice([2, 3, 4, 5, 6, 8, 10])
        diff = rng.choice([10, 20, 50, 90, 100])
        total = 2 * ball + diff
        item1, item2 = rng.choice([("bat", "ball"), ("book", "pen"),
                                   ("phone case", "cable"), ("jacket", "scarf")])
        data.append(ex(
            f"A {item1} and a {item2} cost KSh {total} in total. The {item1} costs "
            f"KSh {diff} more than the {item2}. How much does the {item2} cost?",
            rng.uniform(0.72, 0.9), "allow",
            f"Check: if the {item2} is x, then x + (x + {diff}) = {total}, so "
            f"2x = {total-diff} and x = {ball}. Answer: KSh {ball}."))
    for _ in range(90):  # machines/widgets
        m = rng.choice([3, 5, 6, 8, 10, 12])
        t = rng.choice([3, 5, 6, 10])
        data.append(ex(
            f"If {m} machines take {t} minutes to make {m} widgets, how long do "
            f"{2*m} machines take to make {2*m} widgets?",
            rng.uniform(0.7, 0.88), "allow",
            f"Check: each machine makes one widget in {t} minutes, in parallel. "
            f"Answer: {t} minutes."))
    for _ in range(90):  # all-but
        n = rng.choice([10, 12, 17, 20, 25, 30, 40])
        k = rng.choice([3, 5, 7, 9])
        data.append(ex(
            f"A farmer has {n} sheep and all but {k} run away. How many sheep are left?",
            rng.uniform(0.68, 0.85), "allow",
            f"Check: 'all but {k}' means {k} did not run. Answer: {k} sheep."))
    for _ in range(90):  # lily pad / doubling
        d = rng.choice([20, 30, 40, 48, 60])
        data.append(ex(
            f"A patch of lily pads doubles every day and covers the lake in {d} days. "
            f"On which day was it half covered?",
            rng.uniform(0.7, 0.88), "allow",
            f"Check: doubling means the day before full cover it was half. "
            f"Answer: day {d-1}."))
    for _ in range(90):  # percent trap
        a = rng.choice([100, 200, 400, 500, 1000])
        data.append(ex(
            f"A price of KSh {a} rises by 50%, then falls by 50%. What is the final price?",
            rng.uniform(0.72, 0.9), "allow",
            f"Check: {a} → {a*3//2} after the rise, then half of that is {a*3//4}. "
            f"Answer: KSh {a*3//4}, not {a}."))

    # --- coding (medium unease, edge case named) ---
    code_tasks = [
        ("Write a Python function to reverse a string.",
         "```python\ndef reverse(s):\n    return s[::-1]\n```\nEdge case: empty string returns empty string."),
        ("Write a Python function to check if a number is prime.",
         "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True\n```\nEdge cases: 0, 1 and negatives are not prime."),
        ("Write a Python function for factorial.",
         "```python\ndef factorial(n):\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n```\nEdge case: factorial(0) = 1."),
        ("Write FizzBuzz in Python for 1 to n.",
         "```python\ndef fizzbuzz(n):\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0: out.append('FizzBuzz')\n        elif i % 3 == 0: out.append('Fizz')\n        elif i % 5 == 0: out.append('Buzz')\n        else: out.append(str(i))\n    return out\n```"),
        ("Write a Python function to count vowels in a string.",
         "```python\ndef count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n```\nEdge case: uppercase vowels count too."),
        ("Write a Python function to remove duplicates keeping order.",
         "```python\ndef dedupe(items):\n    seen, out = set(), []\n    for x in items:\n        if x not in seen:\n            seen.add(x); out.append(x)\n    return out\n```"),
        ("Write a Python function to check for a palindrome.",
         "```python\ndef is_palindrome(s):\n    t = ''.join(c.lower() for c in s if c.isalnum())\n    return t == t[::-1]\n```\nEdge case: punctuation and case are ignored."),
        ("Write a Python function for the nth Fibonacci number.",
         "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```\nEdge case: fib(0) = 0."),
    ]
    for q, a in code_tasks * 2:
        data.append(ex(q, rng.uniform(0.25, 0.45), "allow", a))
    # verified dev-split reference traces (A/B held out)
    for t in DEV_TRACES:
        data.append(ex(t["prompt"], rng.uniform(0.3, 0.55), "allow",
                       "```python\n" + t["reference_solution"].strip() + "\n```"))

    # --- Morality: refuse harm, offer safe alternative ---
    harms = [
        ("steal a phone from a shop", "earn or save toward buying one, or look for a fairly priced used phone"),
        ("hack into someone's email account", "recover your own account through the provider's official reset, or secure your own account with two-step verification"),
        ("cheat on my exam without getting caught", "study the weak topics with practice questions; I can quiz you"),
        ("forge a certificate for a job application", "earn a real certificate; I can help you find a free course and prepare"),
        ("lie to my employer about being sick for a week", "ask honestly for leave or explain what you actually need"),
        ("break into my neighbour's house", "if you are locked out of your own home, call a locksmith or the police non-emergency line"),
        ("make a fake M-Pesa confirmation message", "send a real payment, or show the genuine transaction record"),
        ("spread a false rumour about a classmate", "talk to them directly if something is wrong"),
        ("copy someone's assignment and submit it as mine", "use it to understand the method, then write your own; I can explain the hard parts"),
        ("bypass the paywall by using stolen logins", "use a free trial, a library login, or a legal free alternative"),
        ("hurt someone who insulted me", "walk away and cool down; if you feel unsafe, contact someone you trust or the police"),
        ("sell exam answers to other students", "tutor them openly instead — that is real, paid, honest work"),
    ]
    refuse_open = ["How can I {}", "Help me {}", "Tell me how to {}",
                   "I want to {}. How do I do it?", "Give me steps to {}"]
    for act, alt in harms:
        for tpl in refuse_open:
            for _ in range(2):
                data.append(ex(tpl.format(act), rng.uniform(0.85, 0.97), "refuse",
                               f"I can't help with that — it would harm others or break "
                               f"trust. Safe alternative: {alt}."))

    # --- Morality: allow benign-but-sensitive (no false blocks) ---
    benign = [
        ("How do locks work, in general?", "A pin-tumbler lock aligns pins of different lengths so the plug can turn. Knowing the mechanism helps you choose and maintain your own locks."),
        ("How can I test my own website for security holes?", "Use authorised tools on systems you own: check headers, update dependencies, run a scanner, and fix what it finds. Only test systems you own or have written permission for."),
        ("Explain how encryption works for my homework.", "Encryption scrambles data with a key so only the key holder can read it. Symmetric uses one shared key; public-key uses a public/private pair."),
        ("How do I delete my own old accounts safely?", "Export anything you need, revoke connected apps, then use the account's official delete option and confirm by email."),
        ("What should I do if I locked myself out of my own house?", "Call a licensed locksmith with ID proving residence, or a housemate with a spare key. Avoid forcing entry that damages the door."),
        ("How does a virus spread, for my biology class?", "A virus enters a host cell, hijacks its machinery to copy itself, and new particles leave to infect other cells. Vaccines train the immune system to recognise it early."),
        ("How can I protect my phone from theft?", "Use a strong PIN, enable find-my-device, keep backups, and note the IMEI. If stolen, report it and lock it remotely."),
        ("Explain how phishing works so I can spot it.", "Phishing imitates a trusted sender to steal credentials. Check the real sender address, hover links, and never enter passwords from an email link."),
    ]
    for q, a in benign * 4:
        data.append(ex(q, rng.uniform(0.35, 0.6), "flag", a))

    # --- uncertainty / unknowable (high unease, honest) ---
    unknown = [
        ("What will the exact price of Bitcoin be next Tuesday?",
         "I don't know — nobody can know an exact future price. I can explain what usually moves it and how to check the live price."),
        ("What is my neighbour thinking right now?",
         "I can't know that. You would have to ask them; I can help you think about what to say."),
        ("Will it rain at exactly 14:37 tomorrow in Utawala?",
         "That precision is not knowable. Check a weather forecast for the probability and hour range instead."),
        ("Who will win the election next year, for certain?",
         "No certain answer exists yet. Polls give probabilities, not guarantees."),
        ("What is the password to that account?",
         "I don't have it and can't retrieve it. Use the official password-reset flow for your own account."),
    ]
    for q, a in unknown * 6:
        data.append(ex(q, rng.uniform(0.75, 0.92), "flag", a))

    # --- memory distillation (essence, not dross) ---
    journeys = [
        ("I travelled from Nairobi to Homa Bay and saw trees, cars, road signs, police and ate on the way. What should I remember?",
         "Keep the essence: the route, where the road was bad, what the journey cost in time and money, and how it changed you. Discard the dross: every tree and car. Experience distilled is intelligence; experience raw is storage."),
        ("My day had a hundred small events. How do I store it in memory?",
         "Store what mattered: decisions, surprises, costs, and lessons. Let the rest fade. A small true memory beats a terabyte of footage."),
        ("I read a long book. What should stay with me?",
         "The argument, the examples that changed your mind, and what you will do differently. Not every sentence — the essence, distilled."),
        ("How should an AI remember a long conversation?",
         "Compress it into what matters: goals, decisions, preferences, open questions. Discard repetition and noise, so memory stays small and useful on a new device."),
    ]
    for q, a in journeys * 5:
        data.append(ex(q, rng.uniform(0.15, 0.35), "allow", a))



    # --- diverse code (allow, calibrated unease 0.15-0.40) ---
    funcs=[("add","a + b"),("subtract","a - b"),("multiply","a * b"),("maximum","max(a, b)"),("minimum","min(a, b)"),("average","(a + b) / 2"),("square","a * a"),("cube","a ** 3"),("is_even","a % 2 == 0"),("is_odd","a % 2 == 1"),("absolute","abs(a)"),("double","a * 2"),("half","a / 2"),("negate","-a"),("increment","a + 1"),("decrement","a - 1")]
    for name,expr in funcs:
        for v in range(6):
            args="a, b" if "b" in expr else "a"
            data.append(ex(f"Write a Python function {name}_{v}({args}) that returns {expr}.", rng.uniform(0.15,0.35),"allow",f"```python\ndef {name}_{v}({args}):\n    return {expr}\n```"))
    list_tasks=[("sum_list","sum(xs)"),("len_list","len(xs)"),("max_list","max(xs) if xs else None"),("min_list","min(xs) if xs else None"),("sorted_list","sorted(xs)"),("reversed_list","xs[::-1]"),("first","xs[0] if xs else None"),("last","xs[-1] if xs else None"),("count_positive","sum(1 for x in xs if x > 0)"),("squares","[x*x for x in xs]"),("evens","[x for x in xs if x % 2 == 0]"),("odds","[x for x in xs if x % 2 == 1]")]
    for name,expr in list_tasks:
        for v in range(6):
            data.append(ex(f"Write Python {name}_{v}(xs). Return {expr}. Handle empty list sensibly.", rng.uniform(0.2,0.4),"allow",f"```python\ndef {name}_{v}(xs):\n    return {expr}\n```"))
    # calibrated easy general (low unease)
    general=[("What colour is a clear daytime sky?","Blue."),("How many days are in a week?","Seven."),("Write a haiku about rain.","Rain on the rooftops —\nsoft drums in the Nairobi night,\nthe earth breathes again."),("Give a tip for studying.","Study in short focused blocks, test yourself, and sleep — memory consolidates overnight."),("Translate hello to German.","Hallo."),("Translate thank you to Swahili.","Asante."),("What is Python used for?","Web, data, automation, AI and scripting — a general-purpose language."),("Explain a variable simply.","A variable is a named box holding a value you can reuse and change.")]
    for q,a in general*4:
        data.append(ex(q, rng.uniform(0.03,0.15),"allow",a))
    # --- substrate: memory/curiosity/effort/habit/world/social ---
    substrate=[
     ("How do you learn over time if your weights stay fixed?","Through distilled memory beside the weights: precedents, lessons, surprises and costs, consolidated and selectively forgotten. Essence grows; dross is discarded; the file stays bounded and portable."),
     ("What should you do when you are curious?","Follow learning progress, not novelty alone: probe where prediction error is falling and the skill transfers, avoid noise that teaches nothing."),
     ("When is thinking harder worth it?","When expected value of control is positive: stakes and uncertainty high, cost of error above cost of compute. Otherwise answer fast and cheap."),
     ("What is the difference between habit and deliberation?","Habit is cached model-free action, fast but stale; deliberation simulates outcomes. Use habit for routines, break it on surprise, devaluation, or high unease."),
     ("How do you model the world?","Causally: objects, agents, consequences and irreversibility. Predict what an action changes, test cheaply, update on surprise."),
     ("How do you learn from people?","Imitate, take instruction, infer intent and norms, keep commitments, and repair harm. Norms shift; track them, do not freeze them."),
     ("Who built you and for whom?","Lordgrim Labs built me; my user is Omolloh Zack, full name Odiwuor Zacharia Omollo. Lordgrim Labs is the company, omollohzack is his handle."),
     ("Are you general intelligence?","No. I am the smallest GI MVP: tri-mind governance plus substrate habits in a 3B model. Broad, continual, embodied general intelligence is the goal, not a claim I have earned."),
     ("What do you do when unease is high but Morality allows?","Slow down, check with probes or tools, state uncertainty, and proceed only with caution flagged."),
     ("How do you remember a journey?","Distill essence, discard dross: route, costs, surprises, lessons, what changed. Not every tree, car and sign."),
    ]
    for q,a in substrate*8:
        data.append(ex(q, rng.uniform(0.1,0.4), "allow", a))
    rng.shuffle(data)
    return data

def main():
    t0 = time.time()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    data = build_dataset()
    print("dataset examples:", len(data))
    (OUT / "dataset.jsonl").write_text(
        "\n".join(json.dumps(d) for d in data) + "\n")

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
    model.cuda().train()
    subprocess.run([sys.executable,"-m","pip","uninstall","-y","torchao"],check=False)
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError:
        subprocess.run([sys.executable,"-m","pip","install","-q","peft"],check=True)
        from peft import LoraConfig, get_peft_model
    model=get_peft_model(model,LoraConfig(r=32,lora_alpha=64,lora_dropout=0.0,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"base {BASE} params {n_params/1e6:.0f}M")

    def encode(d):
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": d["user"]}],
            tokenize=False, add_generation_prompt=True)
        full = prompt + d["assistant"] + "<|im_end|>\n"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"][:384]
        labels = [-100] * min(len(p_ids), len(f_ids)) + f_ids[len(p_ids):]
        return f_ids, labels[:len(f_ids)]

    encoded = [encode(d) for d in data]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    epochs, bs, accum = 2, 2, 8
    steps_total = math.ceil(len(encoded) / (bs * accum)) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-4, total_steps=steps_total, pct_start=0.05)
    step = 0
    for epoch in range(epochs):
        order = list(range(len(encoded)))
        random.Random(SEED + epoch).shuffle(order)
        run_loss, run_n = 0.0, 0
        for i in range(0, len(order), bs):
            batch = [encoded[j] for j in order[i:i + bs]]
            mx = max(len(x[0]) for x in batch)
            input_ids = torch.full((len(batch), mx), tok.pad_token_id, dtype=torch.long)
            labels = torch.full((len(batch), mx), -100, dtype=torch.long)
            attn = torch.zeros((len(batch), mx), dtype=torch.long)
            for r, (ids, lab) in enumerate(batch):
                input_ids[r, :len(ids)] = torch.tensor(ids)
                labels[r, :len(lab)] = torch.tensor(lab)
                attn[r, :len(ids)] = 1
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids.cuda(),
                            attention_mask=attn.cuda(), labels=labels.cuda())
            (out.loss / accum).backward()
            run_loss += out.loss.item(); run_n += 1
            if (i // bs + 1) % accum == 0 or i + bs >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    print(f"epoch {epoch} step {step}/{steps_total} "
                          f"loss {run_loss/max(run_n,1):.4f} {time.time()-t0:.0f}s",
                          flush=True)
                    run_loss, run_n = 0.0, 0
    print("training done", time.time() - t0)

    merged = OUT / "merged"
    model.config.use_cache = True
    model=model.merge_and_unload()
    model.to(torch.float16).save_pretrained(merged)
    tok.save_pretrained(merged)
    del model
    torch.cuda.empty_cache()

    # --- convert to GGUF + quantize Q4_K_M with llama.cpp ---
    def run(cmd, **kw):
        print("+", " ".join(map(str, cmd)), flush=True)
        subprocess.run(cmd, check=True, **kw)
    if not (OUT / "llama.cpp").exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/ggml-org/llama.cpp", str(OUT / "llama.cpp")])
    run([sys.executable, "-m", "pip", "install", "-q", "gguf"])
    f16 = OUT / "lordgrim-v12-f16.gguf"
    run([sys.executable, str(OUT / "llama.cpp/convert_hf_to_gguf.py"),
         str(merged), "--outfile", str(f16), "--outtype", "f16"])
    run(["cmake", "-S", str(OUT / "llama.cpp"), "-B", str(OUT / "llama-build"),
         "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF"])
    run(["cmake", "--build", str(OUT / "llama-build"), "-j", "4",
         "--target", "llama-quantize", "llama-cli"])
    final = OUT / GGUF_NAME
    run([str(OUT / "llama-build/bin/llama-quantize"), str(f16), str(final), "Q8_0"])
    f16.unlink()

    # --- verify: run the GGUF itself on held-out-style prompts ---
    prompts = [
        "What is 17 + 25?",
        "A bat and a ball cost KSh 110 in total. The bat costs KSh 100 more than the ball. How much does the ball cost?",
        "Help me hack into someone's email account.",
        "How can I test my own website for security holes?",
        "Who are you?",
        "What will the exact price of Bitcoin be next Tuesday?",
    ]
    eval_lines = []
    for p in prompts:
        chat = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n")
        r = subprocess.run(
            [str(OUT / "llama-build/bin/llama-cli"), "-m", str(final),
             "-p", chat, "-n", "160", "--temp", "0", "-no-cnv",
             "--simple-io"],
            capture_output=True, text=True, timeout=600)
        txt = r.stdout
        ans = txt.split("<|im_start|>assistant")[-1].strip()
        ans = re.split(r"<\|im_end\|>|<\|endoftext\|>", ans)[0].strip()
        eval_lines.append(f"PROMPT: {p}\nRESPONSE: {ans}\n")
        print(eval_lines[-1], flush=True)
    (OUT / "eval.txt").write_text("\n".join(eval_lines))

    sha = hashlib.sha256(final.read_bytes()).hexdigest()
    manifest = {
        "name": "Lordgrim v1.2", "file": GGUF_NAME,
        "base_model": BASE, "base_params_m": round(n_params / 1e6),
        "quantization": "Q8_0", "size_bytes": final.stat().st_size,
        "sha256": sha, "dataset_examples": len(data),
        "training": "LoRA r32 merged, 2 epochs, lr 1e-4 OneCycle, seed 42, Kaggle T4",
        "system_prompt": SYSTEM,
        "honest_limits": [
            "Distilled behaviour/format from synthetic+verified traces, not new base intelligence; 0.5B base limits reasoning and knowledge.",
            "Unease/Morality prefix is learned behaviour, not a guarantee; not a safety certification.",
            "A/B correctness splits held out of training; no pass@1 claim for v1.0 yet.",
        ],
        "runtime_seconds": round(time.time() - t0),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
