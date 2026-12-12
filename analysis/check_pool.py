"""Verify the pooled arms: per-row tags, composition, and no leakage."""
import json, collections
from pathlib import Path

for pair in ("glk-en", "glk-fa", "bar-en", "bar-de"):
    own = Path(f"dist/data_value/arms/{pair}/ours/train.jsonl")
    pooled = Path(f"dist/data_value/arms/{pair}/ours_multipivot/train.jsonl")
    if not pooled.exists():
        print(f"{pair:7s} ours_multipivot absent")
        continue
    base = sum(1 for _ in own.open(encoding="utf-8"))
    rows = [json.loads(l) for l in pooled.open(encoding="utf-8")]
    mix = collections.Counter(f"{r.get('tag_language')}-{r.get('tag_pivot')}" for r in rows)
    print(f"{pair:7s} ours {base:7,} -> multipivot {len(rows):7,}   tags: {dict(mix)}")

print()
for pair in ("glk-en", "glk-fa", "bar-en", "bar-de"):
    tp = Path(f"dist/data_value/arms/{pair}/ours/test.jsonl")
    ap = Path(f"dist/data_value/arms/{pair}/ours_multipivot/train.jsonl")
    if not ap.exists():
        continue
    test = [json.loads(l) for l in tp.open(encoding="utf-8")]
    forbidden = {(r[s] or "").strip().lower() for r in test for s in ("low", "pivot")}
    train = [json.loads(l) for l in ap.open(encoding="utf-8")]
    hits = sum(1 for r in train
               if (r["low"] or "").strip().lower() in forbidden
               or (r["pivot"] or "").strip().lower() in forbidden)
    print(f"{'OK  ' if hits == 0 else 'LEAK'}: {pair} multipivot, {hits} train rows in "
          f"its own test set")
