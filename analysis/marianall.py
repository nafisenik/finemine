import json
from pathlib import Path
W = Path("dist/data_value")

def rows(root, tag):
    out = []
    for p in sorted(root.rglob("training_complete.json")):
        if "/marian/" not in str(p):
            continue
        d = json.loads(p.read_text())
        dev = (d.get("dev") or {}).get("best_eval_chrf2pp")
        s = p.parent / "scores.json"
        sc = json.loads(s.read_text()) if s.exists() else {}
        rel = str(p.parent).split("/runs/")[-1].split("/invalid_dropout/")[-1]
        out.append(dict(tag=tag, path=rel, lr=d.get("learning_rate"), do=d.get("dropout"),
                        ep=d.get("epochs"), pairs=d.get("train_pairs"),
                        mins=round((d.get("seconds") or 0) / 60, 1),
                        evals=(d.get("dev") or {}).get("evaluations"),
                        devloss=(d.get("dev") or {}).get("best_eval_loss"),
                        dev=dev, chrf=sc.get("chrf2pp"), bleu=sc.get("bleu"),
                        ter=sc.get("ter"), chrf2=sc.get("chrf2")))
    return out

all_rows = rows(W / "runs", "valid") + rows(W / "invalid_dropout", "INVALID")
print(f"{'arm':14s} {'rate':7s} {'drop':5s} {'pairs':>6s} {'min':>5s} {'ev':>3s} "
      f"{'devloss':>8s} {'devchrF':>8s} {'chrF++':>7s} {'chrF2':>6s} {'BLEU':>6s} {'TER':>7s}")
for r in sorted(all_rows, key=lambda r: (r["tag"] != "valid", r["path"].split("/")[1],
                                         r["lr"] or 0, r["do"] or 0)):
    arm = r["path"].split("/")[1] + ("*" if r["tag"] != "valid" else "")
    f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
    print(f"{arm:14s} {r['lr'] or 0:<7g} {('-' if r['do'] is None else r['do']):<5} "
          f"{r['pairs'] or 0:6d} {r['mins']:5.1f} {r['evals'] or 0:3d} "
          f"{f(r['devloss'],3):>8s} {f(r['dev']):>8s} {f(r['chrf']):>7s} "
          f"{f(r['chrf2']):>6s} {f(r['bleu']):>6s} {f(r['ter']):>7s}")
print("\n* = quarantined: --dropout was recorded but never applied")
print(f"\ntotal marian GPU time: {sum(r['mins'] for r in all_rows) / 60:.1f} h "
      f"over {len(all_rows)} runs")
# zero-shot reference for the same pair, any model
zs = W / "runs/glk-en/zeroshot"
print("\nzero-shot references on this pair:")
for p in sorted(W.joinpath("runs").rglob("scores.json")):
    s = str(p)
    if "glk-en" in s and ("zeroshot" in s or "zero_shot" in s):
        d = json.loads(p.read_text())
        print("  ", s.split("/runs/")[-1], round(d.get("chrf2pp", 0), 2))
