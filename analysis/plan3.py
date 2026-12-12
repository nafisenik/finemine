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
def full_arms(pair):
    out = ["ours"]
    r = RIVAL[pair]
    if pairs_of(pair, r) >= 1000:
        out += [r, MATCHED[r]]
    for b in BASE:
        if pairs_of(pair, b) >= 1000:
            out += [b, f"ours_matched_{b}"]
    return [a for a in dict.fromkeys(out) if pairs_of(pair, a)]
def head_arms(pair):
    r = RIVAL[pair]
    return [a for a in ("ours", r, MATCHED.get(r)) if a and pairs_of(pair, a) >= 1000]
def mins(model, pairs, cap, directions=1):
    return min(pairs * 12 / PPU, cap) * directions * SEC[model] / 60 + EVAL[model] * directions
def price(name, caps, headline_only=()):
    total, runs = defaultdict(float), defaultdict(int)
    epochs_seen = []
    for model, cap in caps.items():
        for pair in PAIRS:
            if model == "marian" and not pair.endswith("-en"):
                continue
            arms = head_arms(pair) if model in headline_only else full_arms(pair)
            for a in arms:
                n = pairs_of(pair, a)
                total[model] += mins(model, n, cap); runs[model] += 1
                epochs_seen.append((pair, a, n, min(12, cap * PPU / max(n, 1))))
            for a in ("ours", RIVAL[pair]):
                if pairs_of(pair, a) >= 1000:
                    total[model] += mins(model, pairs_of(pair, a), cap, 2); runs[model] += 1
            if pairs_of(pair, "ours_multipivot"):
                total[model] += mins(model, pairs_of(pair, "ours_multipivot"), cap)
                runs[model] += 1
    g = sum(total.values())
    print(f"=== {name}")
    for m in sorted(total, key=lambda m: -total[m]):
        print(f"   {m:10s} {runs[m]:4d} runs {total[m]/60:7.1f} h  (cap {caps[m]:,})")
    print(f"   TOTAL      {sum(runs.values()):4d} runs {g/60:7.1f} GPU-h -> "
          f"{g/60/2.1/24:4.1f} days on 3 streams")
    return epochs_seen

price("1. all four models, every arm, 3,000 updates",
      {"nllb600m": 3000, "marian": 3000, "nllb1b3": 3000, "llm_lora": 3000})
print()
e = price("2. three encoder-decoders at 6,000; Qwen at 3,000 on headline arms only",
          {"nllb600m": 6000, "marian": 6000, "nllb1b3": 6000, "llm_lora": 3000},
          headline_only=("llm_lora",))
print()
price("3. all four at 6,000, Qwen headline arms only",
      {"nllb600m": 6000, "marian": 6000, "nllb1b3": 6000, "llm_lora": 6000},
      headline_only=("llm_lora",))
print("\nepochs each arm would actually get at 6,000 updates (largest arms):")
seen = {}
for pair, a, n, ep in e:
    seen[(pair, a)] = (n, ep)
for (pair, a), (n, ep) in sorted(seen.items(), key=lambda kv: -kv[1][0])[:10]:
    print(f"   {pair}/{a:30s} {n:7,} pairs -> {ep:5.2f} epochs")
