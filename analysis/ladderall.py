import json
from pathlib import Path
W = Path("dist/data_value")
for model in ("llm_lora", "nllb1b3"):
    print(f"===== {model}")
    print(f"{'arm':8s} {'rate':8s} {'rank':5s} {'drop':5s} {'min':>5s} {'devloss':>8s} "
          f"{'devchrF':>8s} {'chrF++':>7s} {'BLEU':>6s} {'TER':>7s}")
    for p in sorted(W.joinpath("runs").rglob("training_complete.json")):
        if f"/{model}/" not in str(p):
            continue
        d = json.loads(p.read_text())
        dev = d.get("dev") or {}
        s = p.parent / "scores.json"
        sc = json.loads(s.read_text()) if s.exists() else {}
        arm = str(p.parent).split("/runs/")[-1].split("/")[1]
        f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
        rate = d.get("lora_learning_rate") or d.get("learning_rate")
        print(f"{arm:8s} {rate or 0:<8g} {str(d.get('lora_rank') or '-'):5s} "
              f"{str(d.get('dropout') if d.get('dropout') is not None else '-'):5s} "
              f"{(d.get('seconds') or 0)/60:5.1f} {f(dev.get('best_eval_loss'),3):>8s} "
              f"{f(dev.get('best_eval_chrf2pp')):>8s}"
              f"{'b' if d.get('dev_chrf_backfilled') else ' '} "
              f"{f(sc.get('chrf2pp')):>6s} {f(sc.get('bleu')):>6s} {f(sc.get('ter')):>7s}")
    print()
print("b = dev chrF++ backfilled after training")
