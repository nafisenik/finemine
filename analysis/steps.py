"""How many optimizer steps does each arm actually get at the fixed recipe?

steps = epochs * ceil(examples / (batch_size * accumulation)), with batch 16 and
accumulation 4, so an effective batch of 64.
"""
import json, math
from pathlib import Path

m = json.load(open("dist/data_value/prepare_manifest.json"))["arms"]
EFFECTIVE = 16 * 4
print(f"{'arm':38s} {'train':>9s} {'steps@3ep':>10s} {'steps@12ep':>11s} {'warmup@5%':>10s}")
print("-" * 82)
interesting = [k for k in m if any(
    k.startswith(p) for p in ("glk-en/", "bar-en/")) and (
    "scale" in k or k.endswith(("/ours", "/human", "/lin_blind", "/public_prose",
                               "/ours_multipivot")))]
for k in sorted(interesting, key=lambda k: m[k]["train"]):
    n = m[k]["train"]
    s3 = 3 * math.ceil(n / EFFECTIVE)
    s12 = 12 * math.ceil(n / EFFECTIVE)
    print(f"{k:38s} {n:9,} {s3:10,} {s12:11,} {max(1, round(s3 * 0.05)):10,}")
