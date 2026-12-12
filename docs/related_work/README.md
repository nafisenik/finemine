# Related work

First-pass literature survey, 2026-11-27. Before this, the project had no related work at all:
the ~16 upstream works the code referenced were all things it *consumes* — test sets, baseline
arms, filters — not literature it was positioned against.

Organised by the question each body of work bears on, with a novelty assessment per claim in
this file and the detailed notes in the numbered files. BibTeX in `references.bib`.

## Files

| file | area |
|---|---|
| `01_grounded_and_context.md` | Evidence-conditioned and document-level translation; retrieval-augmented MT |
| `02_wikipedia_bitext_mining.md` | Mining parallel text from Wikipedia and the web |
| `03_synthetic_and_mt_corpora.md` | Machine-translated and LLM-generated corpora as training data |
| `04_quality_vs_quantity.md` | Corpus quality against corpus size, and how size is controlled |
| `05_languages_benchmarks_metrics.md` | Our languages, test sets, models and metrics |
| `06_contamination.md` | Train/test overlap in MT, and how it is measured |
| `07_multipivot_pooling.md` | Pivot selection, multi-pivot transfer, related-language pooling |
| `references.bib` | Every work cited above |

## Novelty assessment

Honest reading of each claim against what was found. No claim is displaced. Two need their
framing stated precisely, because a prior observation exists that must be cited -- which is a
different thing from being anticipated.

### 1. Grounding generation on parallel articles beats blind translation

**Status: no direct prior art found. The closest work is adjacent, not overlapping.**

The retrieval-augmented MT literature (@merx2024mambai, @court2024shortcomings,
@contextvolume2026, @ragcracks2025) retrieves examples to condition *inference* — translate
better right now, with dictionary entries and similar sentence pairs in the prompt. We use the
parallel article to condition *data generation*, and then throw the generator away and train a
small model on the output. Different object: they produce translations, we produce a corpus.

The document-level literature (@post2023escaping, @karpinska2023llm) establishes that whole
documents translate better than sentences in isolation, which supports our choice of unit but
says nothing about grounding on a *parallel* document.

@rasooli2021wikily is the nearest miss and should be read in full. It bootstraps supervision
from Wikipedia structure — first sentences, titles of linked pages, image captions — as seed
parallel data. Same raw signal (interlanguage links), pre-LLM method, and it does not condition
generation on the linked article's prose.

**What remains ours:** using the linked article as *wording evidence while forbidding it as
content*, and the measurement that this beats the same model translating blind. The
`lin_blind` arm (@lin2025construction) is the right control and already in the experiment.

### 2. Mined grounded data beats existing public data at matched size

**Status: the claim stands. The closest prior work controls the same axis we originally did,
so our word-matching is additive to that literature rather than a repair of our own error.**

@vannoord2025quality is the methodological benchmark: four web-crawled corpora, eleven
language pairs, with a size-controlled condition that limits every corpus to the smallest
one's size. Verified from the PDF — they control on **sentence pairs** ("a randomly selected
subset of each corpus that is equal to MaCoCu-V2"), while reporting both sentence pairs *and*
tokens in their Table 1. So the field's best size-controlled comparison controls the same axis
we originally did, and is exposed to the same confound where record granularity differs.

Their headline — cleaner corpora win once size is controlled, noisier ones win at full size —
is the result our `ours_matched_*` arms are a version of.

**What remains ours:** that pair-count matching is not size matching when granularity differs
by an order of magnitude, measured rather than asserted (13-15 words per record for mined
sentences, 149-199 for FineTranslations, 1.6-2.3 for XLEnt entity lists). That is a
contribution *to* this literature rather than a competing result. It also obliges us to report
the pair-matched numbers too, which `results/` does.

### 3. Non-Wikipedia web text trains better than Wikipedia text

**Status: the direction was observed in passing in 2013, under an uncontrolled comparison, by
a paper making a different argument. Ours is the first single-variable measurement of it.**

@smith2013dirt has the relevant rows. Table 12, Spanish-English BLEU over a Europarl
baseline:

| added data | WMT10 | Tatoeba | Fisher |
|---|---|---|---|
| none | 27.21 | 36.13 | 46.32 |
| +Wikipedia-mined | 28.03 | 37.82 | 49.34 |
| +web-mined | **28.50** | **41.07** | **51.13** |
| +both | 28.74 | 41.12 | 52.23 |

Web-mined beats Wikipedia-mined on all three test sets, by most on the out-of-domain ones —
the same direction as our block 30. But read what the paper does with that, verified against
the PDF:

- **They make no Wikipedia-versus-web claim.** Their discussion of Table 12 does not mention
  Wikipedia; it argues that web-mined parallel text is cheap and improves SMT. The `+Wiki` row
  is a reference point, included "in order to determine how the effect of such data compares",
  not a result they draw a conclusion from.
- **The sizes of the two mined sets are never stated.** Table 10 gives sizes in English tokens
  for "the training corpora used in the SMT experiments from Tables 8 and 9" — not Table 12.
  So the comparison is not size-controlled and its sizes are not even recoverable.
- **The two rows use two different mining pipelines**: a simplified version of the Smith et al.
  (2010) Wikipedia aligner against the Common Crawl pipeline. Method is confounded with
  domain.
- Phrase-based SMT with a 5-gram LM and MERT, in 2013, on high-resource Spanish-English.

They do flag a contamination problem we share and should cite: "Wikipedia copied across the
public internet, and we did not have a simple way to filter such data from our mined
datasets."

@pretrained2022hope separately reports that Common-Crawl-trained models often do better on
domain-specific test sets than open-domain ones.

**What remains ours:** the single-variable version. One corpus, one filter, one translation
system, one record granularity, matched pivot-side words, neural models, genuinely
low-resource languages — +4.14 / +1.08 / +1.08 chrF++ on bar-en / als-en / glk-en. That is a
controlled measurement of an effect that had previously only been glimpsed, and it is
reproducible: 751 runs with the code, arm definitions and per-arm sizes published, against a
2013 Moses/MERT setup that cannot be rerun.

**Framing required:** cite @smith2013dirt as a prior observation and do not present the
direction as unprecedented. That is one sentence of positioning. It does not weaken the
result.

### 4. The scale curve: how much more mined data buys

**Status: the direction is well established; our curve adds a per-language saturation point
measured within one corpus.**

Quality-over-quantity at fixed budget is reported by @vannoord2025quality,
@ahmadi2025literary ("corpus quality consistently outperforms quantity"), @dataselect2025 and
@recipe2024parallel (as few as 10K good pairs help substantially). Our measured diminishing
returns — als-en gained 0.00 chrF++ from 2.07x more text at 6.6M words, glk-en gained 2.54
from 5.80x at 84K — agrees with all of them.

**What remains ours:** the specific saturation point per language, and the fact that it is
measured on the same corpus rather than across corpora of differing provenance. Supporting
evidence, not a headline.

### 5. Multi-pivot and related-language pooling help

**Status: the mechanism is established; our contribution is that only a mined corpus can run
this comparison for these languages at all.**

@loresmt2022multipivot reports +2.03 BLEU from multiple pivots on Indic languages, and
+3.67 BLEU / +5.94 chrF combining decoder initialisation with multi-pivot transfer.
@johnson2017google, @zoph2016transfer and @kim2019pivot are the foundations.

**What remains ours:** that only a mined corpus *can* run this comparison for these languages,
since every rival corpus covers a single pivot. That is a point about the resource, not about
multilinguality.

## What to do next

1. **Read @smith2013dirt and @vannoord2025quality in full.** Both bear directly on claims we
   intend to make, and both are currently summarised from one pass.
2. **Check whether the FineTranslations-using papers already ablate source domain.**
   @paralleldata2026 and @translationese2026 both train on FineTranslations. If either splits
   by source domain, claim 3 is fully anticipated and becomes a replication.
3. **Read @rasooli2021wikily in full** — the nearest prior art to the grounding idea.
4. Unsearched areas: data-centric MT at NeurIPS/ICML/ICLR datasets-and-benchmarks tracks;
   LREC dialect resources; WMT shared-task findings papers 2023-2026; dialect-specific MT for
   Bavarian/Alemannic/North Frisian beyond @lin2025construction.
5. Nothing here has been verified against a second source except @smith2013dirt and
   @vannoord2025quality. Search-result summaries were the input for the rest, and a few
   arXiv identifiers in the 2601-2610 range should be confirmed before citing.
