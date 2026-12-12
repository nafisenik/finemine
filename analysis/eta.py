"""Estimate how long the remaining queue takes, from measured wall time per run."""
import json, re
from collections import defaultdict
from pathlib import Path

W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
pairs_of = lambda pair, arm: (man.get(f"{pair}/{arm}", {}).get("train") or 0)

# 1. Measured wall time per run, from consecutive dispatch lines in the sweep logs.
LINE = re.compile(r"^=== (\d\d):(\d\d):(\d\d) (?:best )?([a-z]+-[a-z]+)/([^/]+)/([^/]+)/")
samples = defaultdict(list)          # model -> [(pairs, minutes)]
for log in sorted(Path("logs").glob("sweep*.log")):
    prev = None
    for raw in log.open(encoding="utf-8", errors="replace"):
        m = LINE.match(raw.strip())
        if not m:
            continue
        h, mi, s, pair, arm, model = m.groups()
        now = int(h) * 3600 + int(mi) * 60 + int(s)
        if prev:
            delta = now - prev[0]
            if 0 < delta < 6 * 3600:
                samples[prev[1]].append((prev[2], delta / 60))
        prev = (now, model, pairs_of(pair, arm))
rate = {}
for model, rows in samples.items():
    rows = [r for r in rows if r[1] > 0.5]          # drop skips
    if not rows:
        continue
    # minutes per 1,000 pairs, capped arms excluded from the fit by using the median ratio
    per1k = sorted(mins / max(p, 1) * 1000 for p, mins in rows if p)
    rate[model] = per1k[len(per1k) // 2] if per1k else 0
    med = sorted(m for _, m in rows)[len(rows) // 2]
    print(f"  {model:10s} {len(rows):4d} timed runs, median {med:5.1f} min/run, "
          f"{rate[model]:6.2f} min per 1k pairs")

CAP_STEPS, CAP_FLOOR, PAIRS_PER_STEP = 6000, 15500, 31
def minutes(model, pairs):
    if not pairs:
        return 0
    effective = min(pairs, CAP_FLOOR) if pairs > CAP_FLOOR else pairs
    return effective / 1000 * rate.get(model, rate.get("nllb600m", 3))

PAIRS = ["glk-en", "glk-fa", "bar-en", "bar-de", "mzn-en", "mzn-fa",
         "frr-en", "frr-de", "als-en", "als-de"]
LADDER = ["marian", "llm_lora", "nllb1b3"]
RIVAL = {"glk-en": "human", "glk-fa": "human", "mzn-en": "human", "mzn-fa": "human",
         "bar-en": "lin_blind", "bar-de": "public_prose", "als-en": "public_prose",
         "als-de": "public_prose", "frr-en": "public_prose", "frr-de": "public_prose"}
BASE_ARMS = ["baseline_all", "baseline_finetranslations", "baseline_wikimatrix",
             "baseline_xlent", "baseline_translatewiki", "baseline_wikimedia",
             "baseline_tatoeba"]

def scored(pair, arm, model):
    root = W / "runs" / pair / arm / model
    return len(list(root.rglob("scores.json"))) if root.exists() else 0

total = defaultdict(float)
def add(block, model, pair, arm):
    n = pairs_of(pair, arm)
    if not n:
        return
    for _ in ("to_pivot", "from_pivot"):
        total[block] += minutes(model, n)

for model in LADDER:                                   # block 12
    for pair, arms in (("glk-en", ["human", "ours", "ours_matched_human", "ours_plus_human"]),
                       ("bar-en", ["lin_blind", "ours", "ours_matched_lin", "public_prose"])):
        for a in arms:
            done = scored(pair, a, model)
            if done < 2:
                add("12 ladder", model, pair, a)
for model in LADDER:                                   # blocks 22 and 23
    for pair in PAIRS:
        if model == "marian" and not pair.endswith("-en"):
            continue
        for a in ("ours", RIVAL[pair]):
            add("22 five languages", model, pair, a)
        for a in ("ours_multipivot", "ours_multilingual"):
            add("23 pooled", model, pair, a)
for model in ["nllb600m"] + LADDER:                    # block 24
    for pair in PAIRS:
        if model == "marian" and not pair.endswith("-en"):
            continue
        for a in BASE_ARMS:
            if pairs_of(pair, a) < 1000:
                continue
            add("24 baselines", model, pair, a)
            add("24 baselines", model, pair, f"ours_matched_{a}")

print()
grand = 0
for block in sorted(total):
    print(f"  {block:20s} {total[block]/60:7.1f} GPU-hours")
    grand += total[block]
print(f"  {'TOTAL':20s} {grand/60:7.1f} GPU-hours")
for streams in (1, 3):
    print(f"    across {streams} stream(s): {grand/60/streams/24:5.1f} days "
          f"({grand/60/streams:6.0f} h)")
