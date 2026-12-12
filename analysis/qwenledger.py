"""Matched-size win/loss ledger on the adapter arm, and the adapter against the other models.

Two different questions get confused when someone asks whether a column "looks bad":
whether our corpus loses to a rival *within* that model, and whether that model is weaker
than the others on the same data. The first is about the corpus, the second about the
architecture, and only the first bears on the paper's claim.
"""
import collections
import glob
import json

MODELS = ["nllb600m", "marian", "nllb1b3", "llm_lora"]
scores = collections.defaultdict(dict)
for path in glob.glob("dist/data_value/runs/**/scores.json", recursive=True):
    if "ms3000" not in path:
        continue
    parts = path.split("/")
    pair, arm, model, setting = parts[3], parts[4], parts[5], parts[6]
    if setting != "to_pivot":
        continue
    record = json.load(open(path))
    if (record.get("eval_direction") or record.get("direction")) != "to_pivot":
        continue
    scores[(pair, model)][arm] = record["chrf2pp"]

# A rival is any arm with a matched counterpart; the counterpart names it.
print("=== matched-size comparisons, adapter arm (llm_lora)")
print(f"{'pair':8} {'rival':28} {'rival':>7} {'ours':>7} {'delta':>7}")
wins = losses = 0
for pair in sorted({k[0] for k in scores}):
    table = scores.get((pair, "llm_lora"), {})
    for arm in sorted(table):
        if not arm.startswith("ours_matched_"):
            continue
        rival = arm[len("ours_matched_"):]
        if rival not in table:
            rival = {"public": "public_prose", "lin": "lin_blind"}.get(rival, rival)
        if rival not in table:
            continue
        delta = table[arm] - table[rival]
        mark = "ours" if delta > 0 else "RIVAL"
        wins, losses = (wins + 1, losses) if delta > 0 else (wins, losses + 1)
        print(f"{pair:8} {rival:28} {table[rival]:7.2f} {table[arm]:7.2f} "
              f"{delta:+7.2f}  {mark}")
print(f"\nours wins {wins} of {wins + losses} matched-size comparisons on llm_lora")

print("\n=== the same arm ('ours', full) across model classes")
header = " ".join(f"{m:>10}" for m in MODELS)
print(f"{'pair':8} {header}")
for pair in sorted({k[0] for k in scores}):
    cells = []
    for model in MODELS:
        value = scores.get((pair, model), {}).get("ours")
        cells.append(f"{value:10.2f}" if value is not None else f"{'--':>10}")
    print(f"{pair:8} " + " ".join(cells))
