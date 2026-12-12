"""Price the paper-scope plan: all languages, all models, all baselines, complete+matched.

Conditions kept: one direction (to_pivot), one bidirectional model, multipivot. Nothing else.
"""
import json
from collections import defaultdict
from pathlib import Path

W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
pairs_of = lambda pair, arm: (man.get(f"{pair}/{arm}", {}).get("train") or 0)
PPU = 31
SEC = {"marian": 0.12, "nllb600m": 0.14, "nllb1b3": 0.32, "llm_lora": 0.96}
EVAL = {"marian": 1.0, "nllb600m": 2.0, "nllb1b3": 4.0, "llm_lora": 12.0}
MODELS = ["nllb600m", "marian", "nllb1b3", "llm_lora"]
PAIRS = ["glk-en", "glk-fa", "bar-en", "bar-de", "mzn-en", "mzn-fa",
         "frr-en", "frr-de", "als-en", "als-de"]
RIVAL = {"glk-en": "human", "glk-fa": "human", "mzn-en": "human", "mzn-fa": "human",
         "bar-en": "lin_blind", "bar-de": "public_prose", "als-en": "public_prose",
         "als-de": "public_prose", "frr-en": "public_prose", "frr-de": "public_prose"}
BASE = ["baseline_all", "baseline_finetranslations", "baseline_wikimatrix",
        "baseline_xlent", "baseline_translatewiki", "baseline_wikimedia"]
FLOOR = 1000

def minutes(model, pairs, cap, epochs=12.0, directions=1):
    if not pairs:
        return 0.0
    u = min(pairs * epochs / PPU, cap)
    return u * directions * SEC[model] / 60 + EVAL[model] * directions

def arms_for(pair):
    """Every arm in the comparison for this pair: complete rivals, ours, and ours matched."""
    out = ["ours"]
    rival = RIVAL[pair]
    if pairs_of(pair, rival) >= FLOOR:
        out += [rival, f"ours_matched_{'human' if rival == 'human' else 'lin' if rival == 'lin_blind' else 'public'}"]
    for b in BASE:
        if pairs_of(pair, b) >= FLOOR:
            out += [b, f"ours_matched_{b}"]
    return [a for a in dict.fromkeys(out) if pairs_of(pair, a)]

for cap in (6000, 4000, 3000, 2000):
    total = defaultdict(float)
    runs = defaultdict(int)
    for model in MODELS:
        for pair in PAIRS:
            if model == "marian" and not pair.endswith("-en"):
                continue
            for a in arms_for(pair):
                total[f"A one direction|{model}"] += minutes(model, pairs_of(pair, a), cap)
                runs[f"A one direction|{model}"] += 1
            # bidirectional: one model trained both ways, headline arms only
            for a in ("ours", RIVAL[pair]):
                if pairs_of(pair, a) >= FLOOR:
                    total[f"B bidirectional|{model}"] += minutes(
                        model, pairs_of(pair, a), cap, directions=2)
                    runs[f"B bidirectional|{model}"] += 1
            # multipivot: ours pooled over pivots, scored on this pair
            if pairs_of(pair, "ours_multipivot"):
                total[f"C multipivot|{model}"] += minutes(
                    model, pairs_of(pair, "ours_multipivot"), cap)
                runs[f"C multipivot|{model}"] += 1
    grand = sum(total.values())
    print(f"=== cap {cap} updates")
    for key in sorted(total):
        cond, model = key.split("|")
        print(f"   {cond:18s} {model:10s} {runs[key]:4d} runs {total[key]/60:7.1f} h")
    print(f"   {'TOTAL':29s} {sum(runs.values()):4d} runs {grand/60:7.1f} GPU-h "
          f"-> {grand/60/2.1/24:4.1f} days on 3 streams\n")
