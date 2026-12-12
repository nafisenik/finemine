import json
from collections import Counter
from pathlib import Path
for pair in ("bar-en", "glk-en"):
    rows = [json.loads(l) for l in (Path("dist/data_value/arms") / pair / "ours" / "test.jsonl").open(encoding="utf-8")]
    print(f"=== {pair} test: {len(rows)} rows, keys {sorted(rows[0])}")
    for field in ("source", "domain", "split", "corpus", "origin"):
        vals = Counter(r.get(field) for r in rows if field in r)
        if vals:
            print(f"   {field}: {dict(vals.most_common(6))}")
    for r in rows[:3]:
        print(f"   low:   {r['low'][:90]}")
        print(f"   pivot: {r['pivot'][:90]}")
    lens = sorted(len(r["pivot"].split()) for r in rows)
    print(f"   pivot words: median {lens[len(lens)//2]}, p90 {lens[int(len(lens)*0.9)]}")
