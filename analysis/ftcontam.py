"""Does the FineTranslations arm overlap the test set it is scored on?

FineTranslations is LLM-translated text, so its sentences can come from the same public
sources our test sets do. If its English side carries test sentences, its lead over our
corpus is partly a memorisation effect and the comparison is not a fair one. This is the
check that has to run before those numbers go in a table.

Reported per side: an overlap on the pivot (English) side means the model saw the input it is
asked to translate; an overlap on the low-resource side means it saw the reference.
"""
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def norm(text):
    return " ".join(text.lower().split())


for pair in ("als-en", "bar-en", "glk-en"):
    test = load(f"dist/data_value/arms/{pair}/ours/test.jsonl")
    pivots = {norm(r["pivot"]) for r in test}
    lows = {norm(r["low"]) for r in test}
    for arm in ("baseline_finetranslations", "ours"):
        try:
            train = load(f"dist/data_value/arms/{pair}/{arm}/train.jsonl")
        except FileNotFoundError:
            print(f"{pair:8s} {arm:26s} absent")
            continue
        hit_p = {norm(r["pivot"]) for r in train} & pivots
        hit_l = {norm(r["low"]) for r in train} & lows
        both = sum(1 for r in train
                   if norm(r["pivot"]) in pivots and norm(r["low"]) in lows)
        print(f"{pair:8s} {arm:26s} train={len(train):7,}  test={len(test):5,}  "
              f"pivot-side={len(hit_p):5,} ({len(hit_p) / len(test):6.2%} of test)  "
              f"low-side={len(hit_l):5,}  full-pair={both:5,}")
    print()
