"""Full metrics for the top runs: a jump this size has to be checked for degeneracy."""
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant
W = Path("dist/data_value/runs")
want = {"sel-chrf+pat5+ep12", "sel-chrf+pat5+ep12+lr0.0001",
        "sel-chrf+pat5+ep12+lr0.0003", "sel-chrf+pat5+ep12+lr0.0005"}
print(f"{'arm':26s} {'variant':14s} {'chrF++':>7s} {'BLEU':>6s} {'TER':>7s} {'len':>6s} {'n':>6s}")
for p in sorted(W.rglob("scores.json")):
    r = json.loads(p.read_text())
    v = run_variant(r)
    if v not in want or r["direction"] != "to_pivot" or r["model"] != "nllb600m":
        continue
    if r["arm"] not in ("ours", "human", "lin_blind"):
        continue
    print(f"{r['language']+'-'+r['pivot']+'/'+r['arm']:26s} {v.replace('sel-chrf+pat5+ep12',''):14s} "
          f"{r['chrf2pp']:7.2f} {r['bleu']:6.2f} {r.get('ter',0):7.2f} "
          f"{r.get('length_ratio',0):6.3f} {r.get('sentences', r.get('n',0)):6d}")
