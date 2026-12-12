"""Matched-size losses that are specific to the adapter column.

A rival that beats our corpus on every model is a fact about the corpus. A rival that beats it
only on the adapter arm is a fact about that arm -- and with the adapter path training on half
the examples per update, those are the cells where that difference would show up first. The
two have opposite consequences, so they have to be separated before either is written down.
"""
import collections
import glob
import json

MODELS = ["nllb600m", "marian", "nllb1b3", "llm_lora"]
ALIAS = {"public": "public_prose", "lin": "lin_blind"}

scores = collections.defaultdict(dict)
for path in glob.glob("dist/data_value/runs/**/scores.json", recursive=True):
    if "ms3000" not in path or "/eb" in path:
        continue
    parts = path.split("/")
    pair, arm, model, setting = parts[3], parts[4], parts[5], parts[6]
    if setting != "to_pivot":
        continue
    record = json.load(open(path))
    if (record.get("eval_direction") or record.get("direction")) != "to_pivot":
        continue
    scores[(pair, model)][arm] = record["chrf2pp"]

rows = []
for pair in sorted({k[0] for k in scores}):
    arms = {a for model in MODELS for a in scores.get((pair, model), {})}
    for arm in sorted(a for a in arms if a.startswith("ours_matched_")):
        rival = arm[len("ours_matched_"):]
        rival = rival if rival in arms else ALIAS.get(rival, rival)
        if rival not in arms:
            continue
        deltas = {}
        for model in MODELS:
            table = scores.get((pair, model), {})
            if arm in table and rival in table:
                deltas[model] = table[arm] - table[rival]
        rows.append((pair, rival, deltas))

def fmt(deltas):
    return "  ".join(f"{deltas[m]:+7.2f}" if m in deltas else f"{'--':>7}" for m in MODELS)

header = "  ".join(f"{m:>7}" for m in MODELS)
print(f"{'pair':8} {'rival':26} {header}   verdict")
groups = collections.defaultdict(list)
for pair, rival, deltas in rows:
    seq = [v for m, v in deltas.items() if m != "llm_lora"]
    adapter = deltas.get("llm_lora")
    if adapter is None or not seq:
        verdict = "incomplete"
    elif adapter < 0 and all(v > 0 for v in seq):
        verdict = "ADAPTER-ONLY LOSS"
    elif adapter < 0 and any(v < 0 for v in seq):
        verdict = "rival wins on seq2seq too"
    elif adapter > 0 and any(v < 0 for v in seq):
        verdict = "adapter rescues it"
    else:
        verdict = "ours wins everywhere"
    groups[verdict].append((pair, rival, deltas))
    print(f"{pair:8} {rival:26} {fmt(deltas)}   {verdict}")

print()
for verdict in ("ADAPTER-ONLY LOSS", "rival wins on seq2seq too", "adapter rescues it"):
    items = groups.get(verdict, [])
    if items:
        print(f"{verdict}: {len(items)}")
        for pair, rival, _ in items:
            print(f"   {pair}/{rival}")
