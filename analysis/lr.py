"""Learning-rate and recipe variants, grouped by arm, each against its own baseline."""
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant

W = Path("dist/data_value/runs")
rows = [json.loads(p.read_text()) for p in W.rglob("scores.json")]
fams = {}
for r in rows:
    if r["model"] != "nllb600m" or r["direction"] != "to_pivot":
        continue
    v = run_variant(r)
    if v and "lp" in v and "lr" not in v and "sel" not in v:
        continue                      # pure decoding re-scores belong to their own table
    key = (r["language"], r["pivot"], r["arm"])
    fams.setdefault(key, {})[v or "baseline"] = r

print(f"{'arm':22s} {'setting':42s} {'chrF++':>7s} {'Δ':>6s} {'BLEU':>6s} {'TER':>7s}")
print("-" * 94)
for key in sorted(fams):
    variants = fams[key]
    base = variants.get("baseline")
    if not base or len(variants) < 2:
        continue
    print(f"{key[0]+'-'+key[1]+'/'+key[2]:22s} {'baseline (lr3e-5, 3 epochs)':42s} "
          f"{base['chrf2pp']:7.2f} {'':>6s} {base['bleu']:6.2f} {base.get('ter',0):7.2f}")
    for name, r in sorted(variants.items(), key=lambda kv: -kv[1]["chrf2pp"]):
        if name == "baseline":
            continue
        d = r["chrf2pp"] - base["chrf2pp"]
        print(f"{'':22s} {name:42s} {r['chrf2pp']:7.2f} {d:+6.2f} "
              f"{r['bleu']:6.2f} {r.get('ter',0):7.2f}")
    print()
