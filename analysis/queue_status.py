"""How much of each queued block is done, counted from the manifest and the runs on disk."""
import json
from pathlib import Path
W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
PAIRS = ["glk-en", "glk-fa", "bar-en", "bar-de", "mzn-en", "mzn-fa",
         "frr-en", "frr-de", "als-en", "als-de"]
LADDER = ["marian", "llm_lora", "nllb1b3"]
BASE_ARMS = ["baseline_all", "baseline_finetranslations", "baseline_wikimatrix",
             "baseline_xlent", "baseline_translatewiki", "baseline_wikimedia",
             "baseline_tatoeba"]

def scored(pair, arm, model, variant_contains=None):
    root = W / "runs" / pair / arm / model
    if not root.exists():
        return 0
    n = 0
    for p in root.rglob("scores.json"):
        v = str(p.parent)
        if variant_contains and variant_contains not in v:
            continue
        n += 1
    return n

def prepared(pair, arm):
    return (man.get(f"{pair}/{arm}", {}).get("train") or 0) > 0

# block 15: five pairs x their arms, unit_mixed at the best recipe
B15 = {"glk-en": ["ours", "human", "ours_matched_human", "public_prose", "ours_plus_public",
                  "finetrans_clean"],
       "glk-fa": ["ours", "human", "ours_matched_human", "public_prose", "ours_plus_public"],
       "bar-en": ["ours", "lin_blind", "ours_matched_lin", "public_prose", "finetrans_clean"],
       "mzn-en": ["ours", "human", "ours_matched_human", "public_prose"],
       "mzn-fa": ["ours", "human", "ours_matched_human", "public_prose"]}
done = total = 0
for pair, arms in B15.items():
    for a in arms:
        for d in ("to_pivot", "from_pivot"):
            total += 1
            done += 1 if scored(pair, a, "nllb600m", "unit_mixed") else 0
print(f"block 15  best-policy pass          {done}/{total} runs scored")

# block 12: glk-en + bar-en ladder arms, 3 models, 2 directions
B12 = {"glk-en": ["human", "ours", "ours_matched_human", "ours_plus_human"],
       "bar-en": ["lin_blind", "ours", "ours_matched_lin", "public_prose"]}
done = total = 0
for m in LADDER:
    for pair, arms in B12.items():
        for a in arms:
            for d in ("to_pivot", "from_pivot"):
                total += 1
                done += 1 if scored(pair, a, m) else 0
print(f"block 12  model ladder, glk+bar     {done}/{total} runs (counts any variant)")

# blocks 22/23/24: count the runs they will dispatch
for label, arms, models in (
        ("block 22  five languages, separate", ["ours", "RIVAL"], LADDER),
        ("block 23  five languages, pooled  ", ["ours_multipivot", "ours_multilingual"], LADDER),
        ("block 24  gathered baselines      ", BASE_ARMS, ["nllb600m"] + LADDER)):
    n = 0
    for m in models:
        for pair in PAIRS:
            if m == "marian" and not pair.endswith("-en"):
                continue
            for a in arms:
                names = [a] if a != "RIVAL" else ["human" if pair.startswith(("glk", "mzn"))
                                                  else "lin_blind" if pair == "bar-en"
                                                  else "public_prose"]
                for name in names:
                    if not prepared(pair, name):
                        continue
                    n += 2
                    if label.startswith("block 24") and prepared(pair, f"ours_matched_{name}"):
                        n += 2
    print(f"{label}  {n} runs to dispatch")
print(f"\ntotal scored runs on disk: {sum(1 for _ in W.joinpath('runs').rglob('scores.json'))}")
