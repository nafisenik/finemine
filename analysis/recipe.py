"""Recipe ablation: each variant against its own arm's baseline, per arm."""
import json
from pathlib import Path
import sys
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant

W = Path("dist/data_value/runs")
rows = []
for p in W.rglob("scores.json"):
    with p.open() as h:
        rows.append(json.load(h))

RECIPE = ("select", "label", "dropout", "patience")
fams = {}
for r in rows:
    v = run_variant(r)
    if r["model"] != "nllb600m":
        continue
    key = (r["language"], r["pivot"], r["arm"], r["direction"],
           r.get("trained_on", r["direction"]))
    if v == "" or any(m in v for m in RECIPE):
        fams.setdefault(key, {})[v or "baseline"] = r

print(f"{'arm':34s} {'variant':26s} {'chrF++':>7s} {'Δ':>6s} {'BLEU':>6s} {'TER':>7s}")
print("-" * 92)
for key in sorted(fams):
    variants = fams[key]
    if len(variants) < 2:
        continue
    base = variants.get("baseline")
    if not base:
        continue
    label = f"{key[0]}-{key[1]}/{key[2]} {key[3][:4]}"
    print(f"{label:34s} {'baseline':26s} {base['chrf2pp']:7.2f} {'':>6s} "
          f"{base['bleu']:6.2f} {base.get('ter', 0):7.2f}")
    for name, r in sorted(variants.items()):
        if name == "baseline":
            continue
        d = r["chrf2pp"] - base["chrf2pp"]
        print(f"{'':34s} {name:26s} {r['chrf2pp']:7.2f} {d:+6.2f} "
              f"{r['bleu']:6.2f} {r.get('ter', 0):7.2f}")
