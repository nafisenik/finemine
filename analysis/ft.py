import json
from pathlib import Path
W = Path("dist/data_value/runs")
print("every finetrans_clean / ours run on bar-en to_pivot, with its model and variant:")
for p in sorted(W.rglob("scores.json")):
    rel = str(p.parent).split("/runs/")[-1].split("/")
    if rel[0] != "bar-en" or rel[3] != "to_pivot":
        continue
    if rel[1] not in ("finetrans_clean", "ours", "ours_matched_finetrans"):
        continue
    d = json.loads(p.read_text())
    variant = "/".join(rel[4:]) or "base"
    print(f"  {rel[1]:22s} {rel[2]:9s} {variant:46s} chrF++ {d.get('chrf2pp'):6.2f} "
          f"BLEU {d.get('bleu'):5.2f} TER {d.get('ter'):6.2f} "
          f"len_ratio {d.get('length_ratio', float('nan')):.3f}")
