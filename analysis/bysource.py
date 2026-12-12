"""chrF++ per test-set source. Free: the predictions are already on disk."""
import json
from collections import defaultdict
from pathlib import Path
import sacrebleu

W = Path("dist/data_value")
V = "unit_mixed/sel-chrf/pat5/ep12/lr0.0005/lp0.8"
test = [json.loads(l) for l in (W / "arms/bar-en/ours/test.jsonl").open(encoding="utf-8")]
sources = [r["source"] for r in test]
print(f"bar-en to_pivot, nllb600m, variant {V}")
print(f"{'arm':24s} {'all':>7s} " + " ".join(f"{s:>12s}" for s in
      ("nalibasid", "tatoeba_challenge", "maibaam")))
for armname in ("ours", "finetrans_clean", "lin_blind", "public", "ours_matched_finetrans"):
    p = W / "runs/bar-en" / armname / "nllb600m/to_pivot" / V / "predictions.jsonl"
    if not p.exists():
        print(f"{armname:24s} (not run at this variant)")
        continue
    rows = [json.loads(l) for l in p.open(encoding="utf-8")]
    if len(rows) != len(test):
        print(f"{armname:24s} length mismatch {len(rows)} vs {len(test)}")
        continue
    hyp = [r.get("hypothesis", r.get("prediction", "")) for r in rows]
    ref = [r.get("reference", t["pivot"]) for r, t in zip(rows, test)]
    groups = defaultdict(lambda: ([], []))
    for h, rf, s in zip(hyp, ref, sources):
        groups[s][0].append(h); groups[s][1].append(rf)
    overall = sacrebleu.CHRF(word_order=2).corpus_score(hyp, [ref]).score
    cells = []
    for s in ("nalibasid", "tatoeba_challenge", "maibaam"):
        if s in groups:
            h, rf = groups[s]
            cells.append(f"{sacrebleu.CHRF(word_order=2).corpus_score(h, [rf]).score:6.2f}({len(h)})")
        else:
            cells.append("        -")
    print(f"{armname:24s} {overall:7.2f} " + " ".join(f"{c:>12s}" for c in cells))
