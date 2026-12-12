# Train/test overlap, and how to measure it

Our screening is whitespace- and case-normalised **exact match** on both sides. That is weaker
than the field's practice and the paper has to say so.

## Methods used elsewhere

- @afromt2021 is the concrete recipe to adopt: target-side leakage by **4-gram overlap**,
  comparing the 100k most frequent training 4-grams against all test 4-grams. They report
  5.01 +/- 2.56% average overlap on AfroMT, against 9.50% / 5.49% / 5.53% for IWSLT En-Vi,
  Ja-En and Ar-En. They also track source-target leakage by computing BLEU between the source
  and target sides of the training data: 4.5 +/- 1.3 before cleaning, 0.7 +/- 0.2 after.
- A hieroglyphic-to-German reproducibility study shows the worst case in a formulaic
  low-resource corpus: 32% of test targets matched training data, rising to 50% under 8-gram
  overlap at a 70% threshold. They released a decontaminated test set and corrected baselines.
- Order-based detection with provable guarantees exists for the no-corpus-access case, but we
  have corpus access, so n-gram overlap is the right tool.

## How much it should worry us

@contaminationsurvey2025 and a controlled 1B/8B study on WMT'23 report that contamination
needs sufficient language representation in pretraining to produce measurable effects, and had
virtually **no effect on near-zero-resource FLORES languages** (Achinese, Wolof, Yoruba). That
bounds our risk: glk, mzn and frr are in exactly that regime.

The injected-contamination effect where representation does exist is large — on the order of
30 BLEU in one reported case — so the bound is about our specific languages, not a general
reassurance. bar and als are better represented than glk and should be treated as the exposed
cases.

## The specific risk in our setup

@smith2013dirt names it directly: Wikipedia text is copied across the public internet, so a
web-crawled corpus contains Wikipedia whether or not it says so, and they had no simple way to
filter it. Every one of our `finetrans_*` arms is FineWeb2-derived and therefore carries this,
and our `ours` arms are mined from Wikipedia itself. Exact-match screening will not catch a
reworded copy.

A separate critique worth internalising: selecting recipes on the same benchmark family used
for final evaluation means the benchmark influences both training decisions and the reported
result. We do pick recipes on dev chrF++ and report test chrF++ from the same test sets, which
is defensible, but the Gemma learning-rate sweep is a case where the selection signal must be
dev and was initially read off test. That was caught; it should be stated as a methodological
note rather than left implicit.

## Action

Run an n-gram overlap pass (AfroMT-style, 4-gram) over every arm against its dev and test
splits, and report the numbers per arm in `results/`. Current status in the export's README is
honest about the gap but the gap should be closed before publication.
