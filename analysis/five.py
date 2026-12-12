"""Five languages, into pivot, at the stock recipe: what the data is worth and who it beats."""
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant
W = Path("dist/data_value/runs")
by = {}
for p in W.rglob("scores.json"):
    r = json.loads(p.read_text())
    if r["direction"] != "to_pivot" or (run_variant(r) or "") != "":
        continue
    by[(r["language"], r["pivot"], r["arm"], r["model"])] = r
def arm_size(pair, arm):
    f = Path(f"dist/data_value/arms/{pair}/{arm}/train.jsonl")
    return sum(1 for _ in f.open()) if f.exists() else 0
print(f"{'pair':8s} {'zero':>6s} {'ours':>6s} {'gain':>6s} | {'human':>6s} {'matched':>7s} "
      f"{'Δ':>6s} | {'rival pairs':>11s}")
print("-" * 74)
for lang in ("glk", "bar", "mzn", "als", "frr"):
    for piv in ("en", "fa", "de"):
        key = (lang, piv, "ours", "nllb600m")
        if key not in by:
            continue
        pair = f"{lang}-{piv}"
        zero = by.get((lang, piv, "ours", "zeroshot"))
        ours = by[key]
        rival_arm = "human" if arm_size(pair, "human") else "lin_blind"
        rival = by.get((lang, piv, rival_arm, "nllb600m"))
        matched_arm = ("ours_matched_human" if arm_size(pair, "ours_matched_human")
                       else "ours_matched_lin")
        matched = by.get((lang, piv, matched_arm, "nllb600m"))
        n = arm_size(pair, rival_arm) or arm_size(pair, "public_prose")
        d = (f"{matched['chrf2pp'] - rival['chrf2pp']:+6.2f}" if matched and rival else "     -")
        print(f"{pair:8s} {zero['chrf2pp'] if zero else 0:6.2f} {ours['chrf2pp']:6.2f} "
              f"{ours['chrf2pp'] - (zero['chrf2pp'] if zero else 0):+6.2f} | "
              f"{rival['chrf2pp'] if rival else 0:6.2f} "
              f"{matched['chrf2pp'] if matched else 0:7.2f} {d} | {n:11,d}")
