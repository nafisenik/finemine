import json
from pathlib import Path
W = Path("dist/data_value")
# block 15 = unit_mixed variant under the best recipe
best = [p for p in W.joinpath("runs").rglob("scores.json") if "unit_mixed" in str(p)]
print("block15 scored:", len(best), "/ 54")
# marian probe: dev chrf per variant
rows = []
for p in sorted(W.joinpath("runs").rglob("training_complete.json")):
    s = str(p)
    if "/marian/" not in s:
        continue
    d = json.loads(p.read_text())
    dev = (d.get("dev") or {}).get("best_eval_chrf2pp")
    rows.append((str(p.parent).replace("dist/data_value/runs/", ""),
                 d.get("learning_rate"), d.get("dropout"), dev))
print("\nmarian probe (dev chrF++):")
for r in sorted(rows):
    print(f"  {r[0]:62s} lr={r[1]} do={r[2]} dev={r[3] if r[3] is None else round(r[3],2)}")
# any scored marian test numbers
print("\nmarian test chrF++:")
for p in sorted(W.joinpath("runs").rglob("scores.json")):
    if "/marian/" not in str(p):
        continue
    d = json.loads(p.read_text())
    print(f"  {str(p.parent).replace('dist/data_value/runs/',''):62s} {d.get('chrf2pp')}")
