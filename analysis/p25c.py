"""How many block-25 runs exist per model, and what is still missing."""
import json
from pathlib import Path
rows = []
for p in Path("dist/data_value/runs").rglob("scores.json"):
    if "ms3000" not in str(p):
        continue
    d = json.loads(p.read_text())
    rows.append((f"{d.get('language')}-{d.get('pivot')}", d.get("model"), d.get("arm")))
from collections import Counter
per_model = Counter(m for _, m, _ in rows)
print("scored block-25 runs by model:", dict(per_model))
pairs = sorted({p for p, _, _ in rows})
print("\npairs covered per model:")
for m in ("nllb600m", "marian", "nllb1b3", "llm_lora"):
    got = sorted({p for p, mm, _ in rows if mm == m})
    print(f"  {m:9s} {len(got):2d} pairs: {' '.join(got)}")
print("\n1.3B arms per pair:")
for p in pairs:
    arms = sorted({a for pp, mm, a in rows if pp == p and mm == "nllb1b3"})
    ref = len({a for pp, mm, a in rows if pp == p and mm == "nllb600m"})
    print(f"  {p:8s} {len(arms):2d} of {ref:2d} (600M has {ref})")
