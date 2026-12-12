import json
from pathlib import Path
W = Path("dist/data_value")
rows = []
for p in sorted(W.joinpath("runs").rglob("scores.json")):
    if "ms3000" not in str(p):
        continue
    rel = str(p.parent).split("/runs/")[-1].split("/")
    d = json.loads(p.read_text())
    t = p.parent
    tc = None
    for up in (t, t.parent):
        if (up / "training_complete.json").exists():
            tc = json.loads((up / "training_complete.json").read_text()); break
    rows.append((rel[0], rel[2], rel[1], rel[3], d.get("chrf2pp"),
                 (tc or {}).get("train_pairs"), ((tc or {}).get("seconds") or 0) / 60))
print(f"{'pair':8s} {'model':9s} {'arm':26s} {'dir':10s} {'pairs':>8s} {'min':>6s} {'chrF++':>7s}")
for pair, model, armn, direction, chrf, n, mins in rows:
    print(f"{pair:8s} {model:9s} {armn:26s} {direction:10s} {n or 0:8,} {mins:6.1f} "
          f"{chrf if chrf is None else round(chrf,2):>7}")
