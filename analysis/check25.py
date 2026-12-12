import json
from pathlib import Path
W = Path("dist/data_value")
print("block-25 runs finished so far (ms3000):")
rows = []
for p in sorted(W.joinpath("runs").rglob("training_complete.json")):
    if "ms3000" not in str(p):
        continue
    d = json.loads(p.read_text())
    rel = str(p.parent).split("/runs/")[-1].split("/")
    rows.append((rel[2], rel[0], rel[1], d.get("train_pairs"), (d.get("seconds") or 0) / 60))
for model, pair, arm, n, mins in rows:
    print(f"   {model:10s} {pair:7s} {arm:34s} {n or 0:7,} pairs  {mins:5.1f} min train")
print(f"\n{len(rows)} finished")
