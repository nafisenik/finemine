import json
from pathlib import Path
W = Path("dist/data_value/runs/glk-en")
for armname in ("ours", "finetrans_clean", "ours_matched_finetrans", "human", "ours_matched_human"):
    for p in sorted((W / armname).rglob("scores.json")) if (W / armname).exists() else []:
        rel = str(p.parent).split("/glk-en/")[-1].split("/")
        if rel[2] != "to_pivot" or rel[1] != "nllb600m":
            continue
        d = json.loads(p.read_text())
        print(f"  {armname:24s} {'/'.join(rel[3:]) or 'base':46s} chrF++ {d.get('chrf2pp'):6.2f}")
