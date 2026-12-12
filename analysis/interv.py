"""Pooled and back-translation arms against the plain ours arm, same variant."""
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant
W = Path("dist/data_value/runs")
by = {}
for p in W.rglob("scores.json"):
    r = json.loads(p.read_text())
    if r["model"] != "nllb600m":
        continue
    by[(r["language"], r["pivot"], r["arm"], r["direction"], run_variant(r) or "base")] = r
TARGETS = ["ours_multipivot", "ours_multilingual", "bt_only", "ours_plus_bt"]
for d in ("to_pivot", "from_pivot"):
    print(f"\n### {d}   (chrF++ / BLEU / TER, vs the plain `ours` arm at the same variant)")
    print(f"{'pair':8s} {'arm':20s} {'var':6s} {'chrF++':>7s} {'Δ ours':>7s} {'BLEU':>6s} {'TER':>7s}")
    print("-" * 66)
    for (lang, piv, arm, dd, var), r in sorted(by.items()):
        if dd != d or arm not in TARGETS:
            continue
        base = by.get((lang, piv, "ours", d, var))
        delta = f"{r['chrf2pp'] - base['chrf2pp']:+7.2f}" if base else "      -"
        print(f"{lang+'-'+piv:8s} {arm:20s} {var[:6]:6s} {r['chrf2pp']:7.2f} {delta} "
              f"{r['bleu']:6.2f} {r.get('ter',0):7.2f}")
