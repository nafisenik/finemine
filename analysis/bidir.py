import json
from pathlib import Path
W = Path("dist/data_value/runs")
for p in sorted(W.rglob("scores.json")):
    if "ms3000" not in str(p) or "/both/" not in str(p):
        continue
    d = json.loads(p.read_text())
    rel = str(p.parent).split("/runs/")[-1].split("/")
    print(f"  {rel[0]:7s} {rel[1]:22s} {rel[2]:9s} trained={d.get('trained_on'):5s} "
          f"scored={d.get('direction'):10s} chrF++ {d.get('chrf2pp'):6.2f}")
