"""How badly does the NLLB tokenizer fragment each language?

Fertility = subword tokens per whitespace word. A language the tokenizer was trained on
sits near 1.5-2.0. Much higher means the encoder is reading the language as a stream of
fragments, and no amount of parallel data fixes that -- it is a property of the vocabulary,
not of the corpus.

Compared against each language's donor tag and against English, because the absolute number
is meaningless on its own: Perso-Arabic and Latin scripts tokenize differently for reasons
that have nothing to do with how well the language is covered.
"""
import json, sys
from pathlib import Path
from transformers import AutoTokenizer

WORK = Path("dist/data_value/arms")
PAIRS = {"glk": ("glk-en", "pes_Arab"), "mzn": ("mzn-en", "pes_Arab"),
         "bar": ("bar-en", "deu_Latn"), "als": ("als-en", "deu_Latn"),
         "frr": ("frr-en", "deu_Latn")}
tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")

def fertility(texts, lang_code):
    tok.src_lang = lang_code
    words = tokens = 0
    for text in texts:
        words += len(text.split())
        # -2 for the language tag and </s>, which are not content.
        tokens += max(len(tok(text).input_ids) - 2, 0)
    return tokens / max(words, 1), words

print(f"{'lang':5s} {'n_sent':>7s} {'words':>8s} {'fertility':>9s} "
      f"{'donor-tag':>10s} {'pivot(en)':>10s}  verdict")
print("-" * 76)
for lang, (folder, donor) in PAIRS.items():
    path = WORK / folder / "ours" / "train.jsonl"
    if not path.exists():
        print(f"{lang:5s} {'--':>7s}  not prepared yet")
        continue
    rows = [json.loads(l) for l in path.open(encoding="utf-8")][:4000]
    low = [r["low"] for r in rows if r.get("low")]
    pivot = [r["pivot"] for r in rows if r.get("pivot")]
    own, words = fertility(low, donor)          # low-resource text, donor tag
    eng, _ = fertility(pivot, "eng_Latn")       # its English side
    ratio = own / eng
    verdict = ("tokenizer is a bottleneck" if ratio > 1.6 else
               "mild fragmentation" if ratio > 1.3 else "comparable to English")
    print(f"{lang:5s} {len(low):7d} {words:8d} {own:9.2f} {donor:>10s} "
          f"{eng:10.2f}  {ratio:.2f}x English -- {verdict}")

# The same question for the pivot-side script: is Gilaki worse than Persian itself?
print()
print("Is the low-resource language worse than its donor language on the SAME tokenizer?")
for lang, (folder, donor) in PAIRS.items():
    path = WORK / folder / "ours" / "train.jsonl"
    if not path.exists():
        continue
    rows = [json.loads(l) for l in path.open(encoding="utf-8")][:4000]
    low = [r["low"] for r in rows if r.get("low")]
    with_donor, _ = fertility(low, donor)
    with_own, _ = fertility(low, "eng_Latn")   # tag should not change segmentation much
    print(f"  {lang}: {with_donor:.2f} tokens/word under {donor}; "
          f"{with_own:.2f} under eng_Latn (tag effect {abs(with_donor-with_own):.3f})")
