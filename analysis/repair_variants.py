"""Write the recipe field into runs scored before that field existed, read from their path.

The directory name is the only surviving record of what those runs varied, so this is the
one case where parsing a path is correct rather than lazy. Only runs whose path actually
names a recipe are touched; the other 85 really are baselines and are left alone.
"""
import json
from pathlib import Path

W = Path("dist/data_value/runs")
BASELINE = {"label_smoothing": 0.0, "dropout": None, "select_on": "loss",
            "patience": 0, "epochs": 3}

def from_path(parts):
    recipe = dict(BASELINE)
    seen = False
    for seg in parts:
        if seg.startswith("sel-"):
            recipe["select_on"] = seg[4:]; seen = True
        elif seg.startswith("pat") and seg[3:].isdigit():
            recipe["patience"] = int(seg[3:]); seen = True
        elif seg.startswith("ep") and seg[2:].replace(".", "").isdigit():
            recipe["epochs"] = float(seg[2:]); seen = True
        elif seg.startswith("ls"):
            recipe["label_smoothing"] = float(seg[2:]); seen = True
        elif seg.startswith("do"):
            recipe["dropout"] = float(seg[2:]); seen = True
    return recipe if seen else None

repaired = 0
for p in sorted(W.rglob("scores.json")):
    meta = json.loads(p.read_text())
    if "recipe" in meta:
        continue
    recipe = from_path(p.parent.relative_to(W).parts)
    if recipe is None:
        continue
    meta["recipe"] = recipe
    meta["recipe_source"] = "recovered from run path; this run predates the recipe field"
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"repaired {p.parent.relative_to(W)}")
    print(f"   recipe = {recipe}")
    repaired += 1
print(f"\n{repaired} run(s) repaired")
