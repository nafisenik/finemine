"""Per-model budget: equal within a model's table, which is where the claim lives."""
import json
from collections import defaultdict
from pathlib import Path
W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
pairs_of = lambda p, a: (man.get(f"{p}/{a}", {}).get("train") or 0)
PPU = 31
SEC = {"marian": 0.12, "nllb600m": 0.14, "nllb1b3": 0.32, "llm_lora": 0.96}
EVAL = {"marian": 1.0, "nllb600m": 2.0, "nllb1b3": 4.0, "llm_lora": 12.0}
PAIRS = ["glk-en", "glk-fa", "bar-en", "bar-de", "mzn-en", "mzn-fa",
         "frr-en", "frr-de", "als-en", "als-de"]
RIVAL = {"glk-en": "human", "glk-fa": "human", "mzn-en": "human", "mzn-fa": "human",
         "bar-en": "lin_blind", "bar-de": "public_prose", "als-en": "public_prose",
         "als-de": "public_prose", "frr-en": "public_prose", "frr-de": "public_prose"}
MATCHED = {"human": "ours_matched_human", "lin_blind": "ours_matched_lin",
           "public_prose": "ours_matched_public"}
BASE = ["baseline_all", "baseline_finetranslations", "baseline_wikimatrix",
        "baseline_xlent", "baseline_translatewiki", "baseline_wikimedia"]
def arms_for(pair):
    out = ["ours"]
    r = RIVAL[pair]
    if pairs_of(pair, r) >= 1000:
        out += [r, MATCHED[r]]
    for b in BASE:
        if pairs_of(pair, b) >= 1000:
            out += [b, f"ours_matched_{b}"]
    return [a for a in dict.fromkeys(out) if pairs_of(pair, a)]
def mins(model, pairs, cap, directions=1):
    u = min(pairs * 12 / PPU, cap)
    return u * directions * SEC[model] / 60 + EVAL[model] * directions
for label, caps in (("A: 12 epochs for the small models, caps for the big ones",
                     {"nllb600m": 10**9, "marian": 10**9, "nllb1b3": 6000, "llm_lora": 3000}),
                    ("B: same but Qwen capped at 2000",
                     {"nllb600m": 10**9, "marian": 10**9, "nllb1b3": 6000, "llm_lora": 2000}),
                    ("C: same as A, Qwen only on ours + its rival",
                     {"nllb600m": 10**9, "marian": 10**9, "nllb1b3": 6000, "llm_lora": 3000})):
    total, runs = defaultdict(float), defaultdict(int)
    for model, cap in caps.items():
        for pair in PAIRS:
            if model == "marian" and not pair.endswith("-en"):
                continue
            arms = arms_for(pair)
            if label.startswith("C") and model == "llm_lora":
                arms = [a for a in ("ours", RIVAL[pair], MATCHED.get(RIVAL[pair]))
                        if a and pairs_of(pair, a) >= 1000]
            for a in arms:
                total[model] += mins(model, pairs_of(pair, a), cap); runs[model] += 1
            for a in ("ours", RIVAL[pair]):
                if pairs_of(pair, a) >= 1000:
                    total[model] += mins(model, pairs_of(pair, a), cap, 2); runs[model] += 1
            if pairs_of(pair, "ours_multipivot"):
                total[model] += mins(model, pairs_of(pair, "ours_multipivot"), cap)
                runs[model] += 1
    g = sum(total.values())
    print(f"=== {label}")
    for m in sorted(total, key=lambda m: -total[m]):
        print(f"   {m:10s} {runs[m]:4d} runs {total[m]/60:7.1f} h")
    print(f"   TOTAL      {sum(runs.values()):4d} runs {g/60:7.1f} GPU-h -> "
          f"{g/60/2.1/24:4.1f} days on 3 streams\n")
