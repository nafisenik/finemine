"""Learning rate against the 12-epoch recipe, ours beside the rival, per language."""
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant

W = Path("dist/data_value/runs")
rows = [json.loads(p.read_text()) for p in W.rglob("scores.json")]
by = {}
for r in rows:
    if r["model"] != "nllb600m" or r["direction"] != "to_pivot":
        continue
    by[(r["language"], r["pivot"], r["arm"], run_variant(r) or "baseline")] = r

RECIPE = "sel-chrf+pat5+ep12"
RATES = [("3e-5", RECIPE), ("1e-5", RECIPE + "+lr1e-05"), ("1e-4", RECIPE + "+lr0.0001"),
         ("3e-4", RECIPE + "+lr0.0003"), ("5e-4", RECIPE + "+lr0.0005"),
         ("1e-3", RECIPE + "+lr0.001"),
         ("3e-4 +wu100", RECIPE + "+lr0.0003+wu100"),
         ("1e-3 +wu100", RECIPE + "+lr0.001+wu100")]

for lang, pivot, ours, rival in [("glk", "en", "ours", "human"),
                                 ("bar", "en", "ours", "lin_blind")]:
    print(f"\n### {lang}-{pivot}:  ours   vs   {rival}      (chrF++, and margin)")
    print(f"{'rate':14s} {'ours':>7s} {'Δ':>6s} | {rival:>10s} {'Δ':>6s} | {'margin':>7s}")
    print("-" * 62)
    base_o = by.get((lang, pivot, ours, RECIPE))
    base_r = by.get((lang, pivot, rival, RECIPE))
    for label, variant in RATES:
        o = by.get((lang, pivot, ours, variant))
        r = by.get((lang, pivot, rival, variant))
        if not o and not r:
            continue
        def cell(run, base):
            if not run:
                return "      -      "
            d = run["chrf2pp"] - base["chrf2pp"] if base else 0.0
            return f"{run['chrf2pp']:7.2f} {d:+6.2f}"
        margin = (f"{o['chrf2pp'] - r['chrf2pp']:+7.2f}" if o and r else "      -")
        print(f"{label:14s} {cell(o, base_o)} | {cell(r, base_r)} | {margin}")
