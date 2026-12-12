"""Per-architecture rate probe: what each rate scored, on our arm and the rival's."""
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant
W = Path("dist/data_value/runs")
rows = {}
for p in W.rglob("scores.json"):
    r = json.loads(p.read_text())
    if r["model"] in ("marian", "llm_lora", "nllb1b3"):
        rows[(r["model"], r["arm"], run_variant(r) or "")] = r
R = "sel-chrf+pat5+ep12"
RATES = [("3e-5", R), ("1e-4", R+"+lr0.0001"), ("3e-4", R+"+lr0.0003"),
         ("5e-4", R+"+lr0.0005"), ("1e-3", R+"+lr0.001"),
         ("lora 3e-5", R+"+loralr3e-05"), ("lora 1e-4", R+"+loralr0.0001"),
         ("lora 3e-4", R+"+loralr0.0003"), ("lora 5e-4", R+"+loralr0.0005"),
         ("lora 1e-3", R+"+loralr0.001")]
for model in ("marian", "llm_lora", "nllb1b3"):
    present = [(n, v) for n, v in RATES if any((model, a, v) in rows
                                               for a in ("ours", "human"))]
    if not present:
        continue
    print(f"\n### {model}")
    print(f"{'rate':10s} {'ours':>7s} {'PARME':>7s} {'margin':>7s}")
    print("-" * 34)
    for name, var in present:
        o = rows.get((model, "ours", var))
        h = rows.get((model, "human", var))
        m = (f"{o['chrf2pp'] - h['chrf2pp']:+7.2f}" if o and h else "      -")
        print(f"{name:10s} {o['chrf2pp']:7.2f}" if o else f"{name:10s} {'-':>7s}", end="")
        print(f" {h['chrf2pp']:7.2f}" if h else f" {'-':>7s}", end="")
        print(f" {m}")
# the new zero-shot floor
for d in ("to_pivot", "from_pivot"):
    p = W / "glk-fa/ours/zeroshot" / d / "scores.json"
    if p.exists():
        r = json.loads(p.read_text())
        print(f"\nglk-fa zeroshot {d}: chrF++ {r['chrf2pp']:.2f}  BLEU {r['bleu']:.2f}  "
              f"TER {r.get('ter',0):.1f}")
