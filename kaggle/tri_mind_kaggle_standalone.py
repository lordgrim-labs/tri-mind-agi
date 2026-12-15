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
_EMBEDDED_B64 = (
    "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"
    "I+l9PG23jYBsyNxpYGleXM6JUdQsc01UAMSDUZWm7cLVJ+1FT4xAQ/sblL7oN3ZbLQ0yZg31f6DLkmmrVbRuoopsWCWWTCvm5YLz"
    "//CwEOw8Mkq0m5z42ruLjq1yiBwfaL4WH2kQ6HdwzZ9p38Zfzf/Sp2qNH0CWouZPmKuQXC4zkOgbkeON6KiTSsABoHUE+TRkjKUE"
    "2pAXC+Y6/c1ioUuPeSYu2FJ0g8HfhL5VLvE3G+ZjZZyKSqOh2RCzxGXdIBEKjPHS+KLYbHtLSzRoSJnoFonq2ECo06wwrmWGl3p9"
    "YWdxNckRhJuQ8R1d9gp8vt1xvSaSSW010lADN2JuLKQBjduK5ULwT69c/5LlDV90o4aWnfngqyebNTHTwU3FsPh6hLHdNajEC3wg"
    "svv1v+tfL+tfzz58/ffjr18ff/3+v7FtcKrLJaep2qXeBOFswiJrBTMvU/jC8yv8nOcX7eTVBnMHcRl/IIr9i3+E/TBN8iHqLOY/"
    "e8LlV/i3aZfwE8z0Rwm/Dx56HWmu/xl/YQXSnHbm0MXRw5G7ool0e6QV7Vfe9JoGc7LcrJnOHMVPqGZXqyWxzrSkJ4JuBcx1nXgd"
    "4liBjrA2rOkm1oc277F84ykJnlrLxyG9OU42NYJ7HoFZdmmaVWixo6LqcXrXQwepyPWpkVTG6fem60jTuPTWFVuAyZyD8HiM1P01"
    "kenT6zG37xrto0wyPMJZyBjJ59wQJcLbzh8rNw8nNQid5irXD0kptPtf8BQjSWVE3EbBEGQx5iFpEtLrU2csI1dZn7bGLA0/VO2y"
    "I+/x5d1brYPiSzSalVMQzAryV3OTrppaMAFOsgpmMk3wCh/P6TZhukjjkzM7hsW708BAfK9ZMndG3M7I19X0/ILQJdOCCsxOLYZc"
    "/RP0+AX44sqFqBFIWo0iVrkSyzKHVoR5WJo33t1X4cOxukcq+hRPsHWDVoJmjCuxkqFmlAzFqYyaocaTG900Y4jvab3AmIYpRw/0"
    "dE+nrFplpJUE28pIp6ymsbSQXATujEGMKkT2r8yI8i4N8Z2f0tTwaZOiERydHWzWF/UBJj6oyZWFALhUahEEnwaKrVxc6WrTdAHp"
    "8qRB58af01j5M041+zQ77aoJQUK+saHc74XLFAmQ9e3mcEaY9fiMhndYfZpjzgRF2v5w5d2hKDBa2NVoucyEePJxldbdPcuc1hit"
    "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"
    "KveN6ZHymCEJeqv1gtCE39KAoeBMWppCVOZpQum0k1uKXHOauh/U7WSPsoHYvVLKfJMydLjc4uBzrCtK1s5Wg4o8USrKkTO1SLJl"
    "Xo33sbtIcudejvf1bU7KyFlpjG2ZcY9d5qlVmG3bkCpnf8/pHS2zE4/31LRua2GqvAJ/ansb0yShfCer7mNzkLQl93JcYgIQ3Jwm"
    "SI5P40OLMV9KmH0ZDzp1PP+2ZADBKcZ6E6F1trVBcFNNh91C+kSY0BQs2iyXbniH5FEmDDgeFcSye7BcVj3Xr5BgXUMQwMgrCpMt"
    "thOIVBeeUsqxUUV9NbJmurZ/KBmxbRuMiX2n61dHTHD0t5pq6RG4chcXuHrXvQX/jCTcX3V0FCeJo+L5RQxCZGgZ56vZiTAIk6wh"
    "DY9M0p2aKsmXozM6Y+Z5UX5WUE/Qs4luwtbKT4+RdJwuY+E+qog6kh6Pt7fjUV3ap1WPK7CwjRZNmEA5lFj1ZILO8DzN0JBxMs30"
    "rLFmguqYmh5+zZhPxrBUB+8XS1Juj5YudKwBHRPgeI8Av+Imp+6L4/vWMvGF9wl7YWRKGjDdQBPYIL5i69EREjIFlbQjEyo1Q+fy"
    "Hv4147uvL0jD6E5AJWP9CasJTaw+c/13cVQqoz4xhr4pO99n+upurW2QQFGsoThit4rpwp0vY93JB15fR+a+WrY6Zq3EJQuhEp+v"
    "QoXUTRhqdX6nfI+vkFrfVZ8lEUH/yzkibnS68ejPZYj3gX8kYalC79bFDsKSslhJS2RrbCybJLb1D9CpR2g4cfkyEpHxc6M21GTc"
    "xLEUTabubPwFAnbrEIXGtIoP3xrq243cJW27oUrobZSYHF5WaSrRklc3uGWoIMw2MEI4aLbCv18bzpqYZDG5iu2tklnHTc9oUXgB"
    "62OstG+3iQ+v4xBKCHfQAfNkbI5OdNFZF1l5Gm/Gds6qHSFUBimJYpovLhPskeiZuXiBms5dCnO9Ke7DyJRhYpSK8INb333a73X6"
    "WCSqpopNfPgvvTjU1Ejp8z4Ox7Jwl+czN8OkNms57rBpBKsMc6gvj0q5sPDqEOCgqKnwybYWrIwLpW35mJid2zMsKdiIaQU6NdNR"
    "a+wh3mHk9dCItJdW/kqSkYkUlVX7clx/k99snjnFhvg748Y53NoVj+8pT5xYjATROtVy3rg6Lsqe5hxHqN+offTjWtyajG1GTTWz"
    "hzJxmSl+M1Wuv10USGorsOIoqNGat1r6rO6IIFYwW+JVV804/zFWcoJaaCJW/Xz0MlP5NA1ciWWNvU6KkGoWWZJkV1OSMT3wTdsD"
    "K+k+j6btapHps7Vstk8/jAyWZEyoS2vLqEYyFVorMgscBzxeY6FjT6gxHgQfx+hPVolxVMvYEcSensba7ng7YlQP+kTfDKFb4UJV"
    "lGKJOLjfPkM47BaK6CEHj9ZIFjXRVszLXibmvik/LlxbxvbDhc7/RUfzcEcKPTZyJp5AmbgMXMo9FZ49pGdDDLALNYUrAwsYS4te"
    "2IqZapodqubclrhM+Sxc35aybW1N9bH2xyXN0FqCFEXl6mzA9t6rzJTRRWZmTwwd04bigG6sls0NZoaqVHcTgWwT9y5zC32QiZ3c"
    "NJNVQFmaTAnEvE1nucWtKm6iNRXEbymehWYyZFJYkyqvtQeXG6t2kpTJfYam+GpBZsMbxwXEqeP8SZH5Aqx2iqgUT3k7knpZtlh0"
    "snMZPccOtyP9LaMtSp6mdu3CsgpNK/ctIKvheFRzdjkJmaWWKc16vL1xRX5CwNasldz7Qs2/ZYuZiYNjGMgZp2GuQm8O8KSNt0ns"
    "QPRpnA+0n1aliTdM9kowX9vjsGLBIkP2dQ+z08IFM07alcnNsxvnc3ERfA3padni3FFS3Bhf1e2yU64xUwmVY9prFmx50cmqTOdL"
    "1mp5Xr1tn2Lci85seKH7Rr1h3UhRdGXFxF1PnEQ5pHt7hPydagklMpdnTdlQwW62fhN/LSkgo5EyA3hkjy/q56sDLTjLrnaxm5Ar"
    "OxnoIxvRVPm62+Xls1ouTZ0SPe8sq7LPQCfD6VTLSy2kU0XqOqOyM1UW+Zg8qvYskUv3Kv1275IlwwQTNQoW+lxsV3d21mVwc/QN"
    "DDsgy1BAcStkw3RdYf5kI1Nn+qDDBPh7Y06dy1RNDfXtPHJp2nlLGOUY62m5Bc4EcrfK0T4N9HF+AeURtFX1OuucTJrDSP1ogo39"
    "iIoXMyrXlHQTBv4lOwVCPER5UhY6jXuC+b4PTHW+eA53XM9Zy4UahBSakiJvXeNkcWQzds3SGjCt9bMuZYZCx2gFdSQ8U5TleckB"
    "qWgFR8+Shl1AN8vsP7w6djWKJPW18ub0DsPuz7Q1k5S58aVUxDxQAdLcQGyAJcElT7r4JuVws77ScQ3ctdRabbD1vomkwON1RCIP"
    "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"
    "9nJ7ub3cXm4vt5fby+3l9nJ7ub3cXm4vt5fby+3l9nJ74hZW1jbV7tLV/ke2s1hccRVt2OFk90oPtr9IvXl6k5Nmf63tzvrx9mcV"
    "tZldf1jdLe4/3nzbAvJHCkdcrhbLd7H077ubxXJvMfnI/XsryXe2OQr/Xh9PZjdhLfj4OvLHd9kp4tlvEGrZFNdNYfPJ0cPyenGz"
    "4KLvD7e3119Z8x1K+13Nl6t+L979m7DK/IbHWqUnCNd46X/noWLE4iZV9JufpjvD1VWGteXxggvUsViu4rOeTv65ePDxklz5YldX"
    "oQRo+WLi1VtC0fP4XH8/fi2Xf40lc7aLVqxu7xc3s+vv9j48Csak+hBvwk76XZe1+3ipiucva9fIJVdOdg4z+zkr2kf32V0n3zzx"
    "zA3FRcPzmz2+6D4VF7Oq2m+G+h/tVaCw4dmfUbKG1sqefeGXevozytM8q7X59gpan5az2/Wsz8FF/yvaa3D27t1rbra2GK7zdDm7"
    "nV0u7g9cwPTxXU7TVZO2rmD69vM8lII5jldDGK5OSlMQ75n8YziUw+HOFvzz+/yg/HMoNNo/+tBO3M/ClaPK67vkIjZvQ6mv+9X9"
    "7Hq4Pmp/cKcfxKc8TxeCCAdpehGL9XZNHDYf7uyffDH/IV+6JtUEGy43///N71Ynw8PwAfDuQrVzym7EtxUu5jBUzQmv/XTy70Nd"
    "jq1PKDRq+c3/LRXeGq8XNXLxqGn62TMLACqVDvT0eHsXiWq4AMFu82JjBWaqp2tuVWnXtzQ+Y4VqLD7QXh2sWDSwHn/a8TpY2hT/"
    "9NH35iNFjEMnavPJPrPsFjs81pBt75EKkqQqXMf7tX24Y6/1635GtZ6f2dcqW7q+LXkX63vvNXPbd+21cZu7qa8z3qrtbrTTbYp3"
    "pQvJ5esMhMtGUbhvsby8m3OVnFCWZ83l8C7nk6NwMC7nl/3n0Tfd11+LQj5vnlWBZ933mUIV9aESz6YKz58fFpef9i8B8xt2Tipq"
    "fYtvcKfit1UhMd1uzbf6G0tqKR0oj5Xg+dbeSkP9rFj7y84fP+uY8mamT2zVnw71n0B9dnbGnx1/Tvmz5c+GP2v+dP4Ufxp/sm/H"
    "vh37duzbsW/Hvh37duzbsW/Hvh37Ttl3yr5T9p2y75R9p+w7Zd8p+07Zd8q+Lfu27Nuyb8u+Lfu27Nuyb8u+Lfu27Nuwb8O+Dfs2"
    "7Nuwb8O+Dfs27Nuwb8O+NfvW7Fuzb82+NfvW7Fuzb82+NfvW7Ovs6+zr7Ovs6+zr7Ovs6+zr7OvsK/YV+4p9xb5iX7Gv2FfsK/YV"
    "+xr7Gvsa+xr7Gvsa+xr7Gvsa+xr7VuxbsW/FvhX7VuxbsW/FvhX7VuxLrjpy1ZGrjlx15KojVx256shVR646ctWRq45cdeSqI1cd"
    "uerIVUeuOnLVkauOXHXkqiNXHbnqyFVHrjpy1ZGrjlx15KojVx256shVR646ctWRq45cdeSqI1cduerIVUeuOnLVkauOXHXkqiNX"
    "HbnqyFVHrjpy1ZGrjlx15KojVx256shVR646ctWRq45cdeSqI1cduerIVUeuOnLVkauOXHXkqiNXHbnqyFVHrjpy1ZGrjlx15Koj"
    "Vx256shVR646ctWRq45cdeSqI1cduerIVUeuOnLVkauOXHXkqiNXHbnqyFVHrjpy1ZGrjlx15GpKrqbkakqupuRqSq6m5GpKrqbk"
    "akqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbk"
    "akqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbk"
    "akqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbkakqupuRqSq6m5GpKrqbk"
    "akqupuSqJVctuWrJVUuuWnLVkquWXLXkqiVXLblqyVVLrlpy1ZKrlly15KolVy25aslVS65actWSq5ZcteSqJVctuWrJVUuuWnLV"
    "kquWXLXkqiVXLblqyVVLrlpy1ZKrlly15KolVy25aslVS65actWSq5ZcteSqJVctuWrJVUuuWnLVkquWXLXkqiVXLblqyVVLrlpy"
    "1ZKrlly15KolVy25aslVS65actWSq5ZcteSqJVctuWrJVUuuWnLVkquWXLXkqiVXLblqyVVLrlpy1ZKrlly15KolVy25aslVS65a"
    "ctWSq5ZcteSqJVctuWrJVUuuGnLVkKuGXDXkqiFXDblqyFVDrhpy1ZCrhlw15KohVw25ashVQ64actWQq4ZcNeSqIVcNuWrIVUOu"
    "GnLVkKuGXDXkqiFXDblqyFVDrhpy1ZCrhlw15KohVw25ashVQ64actWQq4ZcNeSqIVcNuWrIVUOuGnLVkKuGXDXkqiFXDblqyFVD"
    "rhpy1ZCrhlw15KohVw25ashVQ64actWQq4ZcNeSqIVcNuWrIVUOuGnLVkKuGXDXkqiFXDblqyFVDrhpy1ZCrhlw15KohVw25ashV"
    "Q64actWQq4ZcNeSqIVcNuWrIVUOuGnLVkKuGXDXkqiZXNbmqyVVNrmpyVZOrmlzV5KomVzW5qslVTa5qclWTq5pc1eSqJlc1uarJ"
    "VU2uanJVk6uaXNXkqiZXNbmqyVVNrmpyVZOrmlzV5KomVzW5qslVTa5qclWTq5pc1eSqJlc1uarJVU2uanJVk6uaXNXkqiZXNbmq"
    "yVVNrmpyVZOrmlzV5KomVzW5qslVTa5qclWTq5pc1eSqJlc1uarJVU2uanJVk6uaXNXkqiZXNbmqyVVNrmpyVZOrmlzV5KomVzW5"
    "qslVTa5qclWTq5pc1eSqJlc1uarJVU2uanJVk6uaXNXkqiZXNbmqyVVNrpxcOblycuXkysmVkysnV06unFw5uXJy5eTKyZWTKydX"
    "Tq6cXDm5cnLl5MrJlZMrJ1dOrpxcOblycuXkysmVkysnV06unFw5uXJy5eTKyZWTKydXTq6cXDm5cnLl5MrJlZMrJ1dOrpxcObly"
    "cuXkysmVkysnV06unFw5uXJy5eTKyZWTKydXTq6cXDm5cnLl5MrJlZMrJ1dOrpxcOblycuXkysmVkysnV06unFw5uXJy5eTKyZWT"
    "KydXTq6cXDm5cnLl5MrJlZMrJ1dOrpxcOblycuXkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK"
    "5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5Erk"
    "SuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK5ErkSuRK"
    "5ErkSuTKyJWRKyNXRq6MXBm5MnJl5MrIlZErI1dGroxcGbkycmXkysiVkSsjV0aujFwZuTJyZeTKyJWRKyNXRq6MXBm5MnJl5MrI"
    "lZErI1dGroxcGbkycmXkysiVkSsjV0aujFwZuTJyZeTKyJWRKyNXRq6MXBm5MnJl5MrIlZErI1dGroxcGbkycmXkysiVkSsjV0au"
    "jFwZuTJyZeTKyJWRKyNXRq6MXBm5MnJl5MrIlZErI1dGroxcGbkycmXkysiVkSsjV0aujFwZuTJyZeTKyJWRK/y3/zPsW5GrilxV"
    "5KoiVxW5qshVRa4qclWRq4pcVeSqIlcVuarIVUWuKnJVkauKXFXkqiJXFbmqyFVFripyVZGrilxV5KoiVxW5qshVRa4qclWRq4pc"
    "VeSqIlcVuarIVUWuKnJVkauKXFXkqiJXFbmqyFVFripyVZGrilxV5KoiVxW5qshVRa4qclWRq4pcVeSqIlcVuarIVUWuKnJVkauK"
    "XFXkqiJXFbmqyFVFripyVZGrilxV5KoiVxW5qshVRa4qclWRq4pcVeSqIlcVuarIVUWuKnJVkauKXFXkqiJXFbmqyFVFripyVZGr"
    "ilxV5Apvd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH"
    "2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1v"
    "d7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd8XbH2x1vd7zd"
    "8XbH2x1vF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X"
    "3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvw"
    "duHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3"
    "C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxd"
    "eLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C"
    "24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfe"
    "LrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B2"
    "4e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcL"
    "bxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14"
    "u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLb"
    "hbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94u"
    "vF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh"
    "7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtv"
    "F94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi7"
    "8Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuF"
    "twtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68"
    "XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHt"
    "wtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X"
    "3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvw"
    "duHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3"
    "C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxd"
    "eLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C"
    "24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfe"
    "LrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B2"
    "4e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcL"
    "bxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14"
    "u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLb"
    "hbcLbxfeLrxdeLvwduHtwtuFtwtvF94uvF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbxfeLrxdeLvwduHtwtuFtwtvF94u"
    "vF14u/B24e3C24W3C28X3i68XXi78Hbh7cLbhbcLbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sN"
    "bze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze8"
    "3fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2"
    "w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sN"
    "bze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze8"
    "3fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2w9sNbze83fB2"
    "w9sNbze83fB2w9sNbze83fB2w9sNbze83fB262KdL3KFtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni7"
    "4e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2G"
    "txvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxve"
    "bni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni7"
    "4e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2G"
    "txvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxve"
    "bni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni7"
    "4e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2G"
    "txvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxve"
    "bni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni7"
    "4e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2G"
    "txvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxve"
    "bni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni7"
    "4e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2G"
    "txvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxve"
    "bni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni7"
    "4e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2G"
    "txvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxve"
    "bni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni7"
    "4e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2G"
    "txvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxvebni74e2Gtxve"
    "bni74e2Gtxvebni74e2Gtxvebni74e2GtxvebrGeON5ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3"
    "G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95u"
    "eLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh"
    "7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G95ueLvh7Ya3G94Ot6PtYDvWDrUj7UA7zg6zo+wgO8YOsSPsADu+Dq+j6+A6tg6tI+vAOq4O"
    "q6PqoDqmDqkj6oA6ng6no+lgOpYOpSPpQDqODqOj6CA6hg6hI+gAOn4On6Pn4Dl2Dp0j58A5bg6bo+agOWYOmSPmgDleDpej5WA5"
    "Vg6VI+VAOU4Ok6PkIDlGDpEj5AA5Pg6Po+PgODYOjSPjwDguDouj4qA4Jg6JI+KAOB4Oh6PhYDgWDoUj4UA4Dg6Do+AgOAYOgSPg"
    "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"
    "WGMy1ZtUUYeyLupTtkXdym5TzzLWtkx1LlXUv6yLuphtUS+z29TRjDU1U31NFXU366IeZ1vU6ew29TtjLc9U11NFvc+6qAPaFvVB"
    "u03d0FhDNNUTVVFntC7qj7ZFXdJuU680ToNLdUxV1Deti7qnbVEPNU6HO9udphoqqG7PVPVhpqoxOzWMyO7uVP90zj6L8I9X/9dJ"
    "VZ+96rdY314v7sNPruY/hH/ff72dh39eru7u+l2X8/U6/Pj97GZx/TXcMbv+sLpb3H+84efzqw/zd/ez+DJePSwXl6urOXfc3N5/"
    "DX+57l/k/FV4McvZDQ99fbl+dz1ffrj/yCM/LC/fjd+1XnxYzu4f7ubx9b2fbO4+mh1PLt58F7a6vVv1zxU2+X/61zXf22hyN+8f"
    "Y7lYfpjcf+zv5q7J6n3812r5Yb6+n1yubm5Wy8n64WI9//PDfHk5D1us7+/63daT2WS2vJpcTI6Wq/vJcn7Zfyizu/7z6Hdb3i8+"
    "PKwe1m9OJ/80W89P1vPlenG/+GF+PPnv8dOY8MftarG8X59O/iV8LvmBP/QbTqrTyT+vJuGhbx7uZ/07mC2/ThbL24f7ycPyun8u"
    "Xum6/00u3i8uZ/eL8EJnX9eTVf/zu8+L9fyUz+Hh4npx+e6+fzv8NjbxeDW7uIy/ldll/FUUufCtJIVNw4b9p7274XbkXvFw/cZ7"
    "W4UffFxcXc2X46+l/x/7znZ31e4refn/y/9f/v+/+/9DY/DyMbz8/+X///v/f/crv+/cbn/pX87e/+mhqub0Tft/PLO7MtIR8d3+"
    "blNt9Xf/+It7u7mLO7v6YX4XeoSz662O7sXd7PLT/H797mJ2Peu7lFd7/d3RLfa6vXtbHa3Hu75jGxbd3/+4e5hPFu9jz3fYdnL0"
    "5njy9pwe7o8/9f3OSd/fvQu9Vj6SvpPbfyr9R8oGN7P7y4/zq9PJ/x26npPLj7P+Ue77N88u/ete3c2vjifzL5fz2/v+aWb3m+dZ"
    "9B3jviO87l/J9fxksrqbXK36Luv85M8Pq/D4ubO9eaTvh51mk62N+n9f9I+6vp6tP07m68vZ7Tx2kpfzL/ebV3U6+eOy70L3f7tZ"
    "9J9ov/v2o9zMPqX97ubrh+v7yf85u+470792b/zo7Y8/nb/Zzet9/8vZzvbR2zfnu1u9D69wpyM+9kBPdMJfH71++vn7jSZvnvEC"
    "Xo8cfWOb/elPr1/3aXv6iWdHF28vz6/ezJ/e9M3RM575T69++tOBj2mnibCtJuL/+Os1EWSpj8pjzcX96nb1br26u99rJrbu2Wse"
    "8r1HV/PbAy3Dzjank/Cf/gC4DSe3y3CCGp6r3yyeFS/6U+L+/DfcsY6H8c1DPEvuG475+1U4RO+/L++f3d7OZ3eT1bJvMGbrye3d"
    "/K4/kV7058LzdEgvL68frkLb8d9okPrjqm8DruYcif1zza6v0+P1B2P4LYWfbz3McX9kr1br4UR+dn37cXYxv+8Pwuv+Sdc3/X/C"
    "qfzsh9nietY3LPF99a9tPrv82B/z89v+0H7of7mX4bAeeYWx0elbjcnl18t+/6P4mmODs55fvz+5Xq1u+xZ11h/l68n/mF0/zP/l"
    "7m51t9tkhJdHk/FrtyU/vrqIRwxBuiz+fsXf6Vz3B+dPO+EPW4Vud7ybzXmAj/PLT++Wq3c5riPH3I97D3a+fX//2HyV85AXcYO9"
    "59889Sy9vMPN1fCIF5tHzHvF30UI+ubX8Wr09XzLHl/YgyP369inxz1fXu2+cX4B57yn9JftF3vwN3C+1xLpr45z39QWXbxfv7ud"
    "jQhdecd+RyXdefThbnb78bg/5mZ398eTD6vZ9YEOyyM7nE744VYj1bdPi74rkdun+eLDx4vVQ9//OLpa3PHZTsK7Xr/5fthldrGe"
    "L+8n7/tnTg/4sW+flqvJ6uH+wyoc2+ywaZYm6499OxlakvDKJkfv55/DP+LDxsfhZYYXE15oaO5m201m6AHdXq9o2orX2PetwvFO"
    "q8cOuVd194lNaf5+oEm6mnz+OF9O3i/uwnMv//wwfyjazre8gvO+M5deyz/8A6+lf+If+r3yjxfr/fefH+TfV8vQHeyborvQQoYm"
    "83dsyGZbDVY+dK6Klu2KAy4eOFevHjmgvqk140iOh/PuI+4f4bkhyi/kL7u7LR+ur39mgzY85uXoY443ajzAZteLg5/L7luJrcJN"
    "uHPJTjf84D62A8PfwwPTmNzvPzA/v0l3Hvqg8hu8/Dm/yeHLaa999F/rZK5sHfvDdnnVN47z9WNt5dXiPz/1ZxSz8QZz7969VnNr"
    "iyPamWc0nU/udRqbLNqA3Dy9fTie/HA8+Xw+2W4vJ5/7z2XyefKP/zCpJkefJ3/f/2evm/Nm0/7cr+5n1+8uV+v+2cILOJ/0ncL+"
    "efpjLpyMpbZzv7Hsm+WbVd/UbW23TueoaXzmy+JyRUu127OL7XHfCb2d3eXhnP6NrYeGl05s6N1uNYrp0deTUNAltZznp5P/vmn2"
    "8hahSfzd2sC3RfCtD1jRSYr/nA3/bM7PDzYVb3W827l4dmNIl+VAYxg+u/Dj7QN9+zWf/5JG8W1qUDZvPx5122//fvvDuc/Pe6CR"
    "0tYDhQ323sB6eCA98ay/7Gny53RSfFCxgXy6S1ruX21no3osDNV+GPaa0vpXP+ktW8tw+PZH2fJ+vddUbt+1105u7j5KvazbWd89"
    "Gm8eD228Mxp8uVouYzO42YGz0QBHuYlM/abYP9tqT2lwvo+PvdPShsHn80lqmD/3jVnoyn6d3PRPEZoG9qQ56buF8ZHT+SZNzk3f"
    "iv1LOG/Nrys8fDiDD53GrVPfYzqR5Xl78V42O118pe+cepTX8/BCyhPi+D0QHiqf6q6DpS0/hDPp+4/9R3awaVz/6m3j6Anr5scc"
    "EsMdu1MfDm32Lc3i2/PHz3rfxibz7chz02g+0fbFs/a3mw7w6HsoD/zdBqZ8i+kfaYfyvV+knz/yEe0+7lX+zC82D5p//OgL3f64"
    "9z/Tkdd2+dhrO9SCNX/1k+X316vZ/dY8lgP9wrJpWyzX87v7d7erMANktdxv4MY22Gvmdjc6isfvu+XDTd+QfBlv7p7aKXbP+rPb"
    "9eV8iWilViE0GcdFo/j2ev4+/KA/ae3PL/tz0LvQJXtP6xOO4dh8LJZX8y+B1mK79qVvcR6u+yZmeCH9A3+az2+hPc52j5Ia9p27"
    "NbJ3ubpdhPPp0N7wZMMTXM/6x18/9I8an+Ro9v6+f4DdHYeZNDR5ZQevOv/9OnBxDla8+XnsUGwlOZTJ+aZmpxn5Qq92jiSjQGHY"
    "sh7plujJtsfy662e92xp67PdrUO5p52tFT8EjTywdh/4NBQGOw3vI/65+8lp/8Bvf4uzwNn1YhbU+bFzwJv5Xf84n97Fo2rvwN+/"
    "e++w397kiPOa8WN9dMvTdCa01QfhR8fRv8NUtdkiHuOf5n2noX/T56njMnQrcuPQ9xX6bfLpXoAinvUqP/TWjnFzTj/D2dTs8m61"
    "jkq3/o6WZ/7nh/48rN9m6IfFU8NwvM1nd9eL5GFxgIEmJnZqwlnpYpnfUd9QLJb9A8U2pX+rn+a390NLsOh7cnfpUwic33eNVp+D"
    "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"
)

DEFAULT_MODEL = "ibm-granite/granite-4.0-micro"
ARMS = ["W", "W+Self", "W+Tools", "W+O"]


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
    tasks_path = os.path.join(repo, "tasks", "correctness-hard-v1.json")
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

    def __init__(self, model_id, mod):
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
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None)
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
def run_split(mod, backend, tasks, split, out_dir, limit=None):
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
    runner = mod.CorrectnessRunner(backend, logger, seed=mod.DEFAULT_SEED)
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
        backend = TransformersBackend(args.model, mod)
        manifest["dtype"] = backend.dtype
        manifest["device"] = backend.device
    for split in splits:
        _, wall = run_split(mod, backend, tasks, split, args.out, limit)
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
