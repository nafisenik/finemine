"""Remaining GPU time, estimated per update rather than per pair.

Time scales with optimiser updates, not with corpus size: a 255k-pair arm at 3 epochs and a
9.6k-pair arm at 12 epochs are the same amount of work. So fit seconds-per-update per model
from every run that recorded its own duration, then price the queue in updates.
"""
import json
from collections import defaultdict
from pathlib import Path

W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
pairs_of = lambda pair, arm: (man.get(f"{pair}/{arm}", {}).get("train") or 0)
PAIRS_PER_UPDATE = 31          # measured: glk-en ours, 9,645 pairs, 302 updates per epoch

def updates(pairs, epochs=12.0, cap=6000, floor=15500):
    natural = pairs * epochs / PAIRS_PER_UPDATE
    return min(natural, cap) if pairs > floor else natural

fit = defaultdict(list)
for p in W.joinpath("runs").rglob("training_complete.json"):
    d = json.loads(p.read_text())
    seconds, n = d.get("seconds"), d.get("train_pairs")
    model = d.get("model")
    if not (seconds and n and model) or model == "zeroshot":
        continue
    u = updates(n, float(d.get("epochs") or 3), d.get("max_steps") or 10 ** 9, 0)
    if u > 50:
        fit[model].append(seconds / u)
sec_per_update = {}
print("fitted from completed runs:")
for model, rows in sorted(fit.items()):
    rows.sort()
    sec_per_update[model] = rows[len(rows) // 2]
    print(f"  {model:10s} {len(rows):4d} runs, {sec_per_update[model]:5.2f} s per update")
# Evaluation is a generation pass over the test set and is charged per run.
EVAL_MIN = {"nllb600m": 2.0, "marian": 1.0, "nllb1b3": 4.0, "llm_lora": 12.0}
DEFAULT = sec_per_update.get("nllb600m", 0.2)

def run_minutes(model, pairs):
    if not pairs:
        return 0.0
    return (updates(pairs) * sec_per_update.get(model, DEFAULT) / 60
            + EVAL_MIN.get(model, 3.0))

PAIRS = ["glk-en", "glk-fa", "bar-en", "bar-de", "mzn-en", "mzn-fa",
         "frr-en", "frr-de", "als-en", "als-de"]
LADDER = ["marian", "llm_lora", "nllb1b3"]
RIVAL = {"glk-en": "human", "glk-fa": "human", "mzn-en": "human", "mzn-fa": "human",
         "bar-en": "lin_blind", "bar-de": "public_prose", "als-en": "public_prose",
         "als-de": "public_prose", "frr-en": "public_prose", "frr-de": "public_prose"}
BASE_ARMS = ["baseline_all", "baseline_finetranslations", "baseline_wikimatrix",
             "baseline_xlent", "baseline_translatewiki", "baseline_wikimedia",
             "baseline_tatoeba"]
scored = lambda pair, arm, model: len(list((W / "runs" / pair / arm / model).rglob(
    "scores.json"))) if (W / "runs" / pair / arm / model).exists() else 0

total = defaultdict(float)
count = defaultdict(int)
def add(block, model, pair, arm, skip_if_scored=False):
    n = pairs_of(pair, arm)
    if not n or (skip_if_scored and scored(pair, arm, model) >= 2):
        return
    total[f"{block}|{model}"] += 2 * run_minutes(model, n)
    count[f"{block}|{model}"] += 2

for model in LADDER:
    for pair, arms in (("glk-en", ["human", "ours", "ours_matched_human", "ours_plus_human"]),
                       ("bar-en", ["lin_blind", "ours", "ours_matched_lin", "public_prose"])):
        for a in arms:
            add("12 ladder", model, pair, a, skip_if_scored=True)
    for pair in PAIRS:
        if model == "marian" and not pair.endswith("-en"):
            continue
        for a in ("ours", RIVAL[pair]):
            add("22 separate", model, pair, a)
        for a in ("ours_multipivot", "ours_multilingual"):
            add("23 pooled", model, pair, a)
for model in ["nllb600m"] + LADDER:
    for pair in PAIRS:
        if model == "marian" and not pair.endswith("-en"):
            continue
        for a in BASE_ARMS:
            if pairs_of(pair, a) < 1000:
                continue
            add("24 baselines", model, pair, a)
            add("24 baselines", model, pair, f"ours_matched_{a}")

print(f"\n{'block':20s} {'model':10s} {'runs':>5s} {'GPU-hours':>10s}")
grand = 0.0
by_block = defaultdict(float)
for key in sorted(total):
    block, model = key.split("|")
    print(f"{block:20s} {model:10s} {count[key]:5d} {total[key]/60:10.1f}")
    grand += total[key]
    by_block[block] += total[key]
print()
for block, mins in sorted(by_block.items()):
    print(f"  {block:20s} {mins/60:7.1f} GPU-hours")
print(f"  {'TOTAL':20s} {grand/60:7.1f} GPU-hours")
print()
for streams, eff in ((1, 1.0), (3, 2.1)):
    hours = grand / 60 / eff
    print(f"  {streams} stream(s) (x{eff} effective throughput): "
          f"{hours:6.0f} h = {hours/24:4.1f} days")
