"""Find runs whose scores.json predates the `recipe` field but whose PATH says otherwise.

Such a run reports as a baseline because run_variant reads the fields, and the fields are
absent. It then sits in the report indistinguishable from the real baseline of its arm --
which is how a tuned 17.34 gets read as the untuned score.
"""
import json
from pathlib import Path

W = Path("dist/data_value/runs")
RECIPE_SEGMENTS = {"sel-chrf": ("select_on", "chrf"), "sel-loss": ("select_on", "loss")}
mismatched, missing_recipe = [], 0
for p in sorted(W.rglob("scores.json")):
    meta = json.loads(p.read_text())
    rel = p.parent.relative_to(W)
    segs = [s for s in rel.parts
            if s.startswith(("sel-", "pat", "ep", "ls", "do")) and s != "epoch"]
    if "recipe" not in meta:
        missing_recipe += 1
        if segs:
            mismatched.append((str(rel), segs, meta.get("chrf2pp")))
print(f"{missing_recipe} scored runs have no recipe field (scored before it was added)")
print(f"{len(mismatched)} of those have a recipe in their PATH and so mis-report as baseline:")
for rel, segs, score in mismatched:
    print(f"  {rel}")
    print(f"      path says {segs}, chrF++ {score}")
