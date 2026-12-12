import json
from pathlib import Path
W = Path("dist/data_value/runs/glk-en")
for armname in ("ours", "finetrans_clean"):
    for p in sorted((W / armname).rglob("scores.json")):
        rel = str(p.parent).split("/glk-en/")[-1].split("/")
        if rel[2] != "to_pivot" or rel[1] != "nllb600m":
            continue
        v = "/".join(rel[3:]) or "base"
        if "lr0.0005" in v or v == "base" or v == "unit_mixed":
            d = json.loads(p.read_text())
            print(f"  {armname:18s} {v:46s} chrF++ {d.get('chrf2pp'):6.2f}")
