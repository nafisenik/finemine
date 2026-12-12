# Corpus quality against corpus size, and how size gets controlled

The question we spent a day on: when people say "at matched size", what do they match?

## The methodological benchmark

@vannoord2025quality (COLING 2025) is the paper to beat. MaCoCu, ParaCrawl, CCMatrix and
CCAligned, eleven low- to medium-resource European pairs, with both human and automatic
evaluation, and a size-controlled NMT condition.

Read from the PDF rather than a summary:

- The control is "a randomly selected subset of each corpus that is equal to MaCoCu-V2" —
  i.e. **matched on sentence pairs**.
- Their Table 1 reports sizes in *both* thousands of sentence pairs and thousands of tokens,
  so the distinction is visible to them, but the control is on pairs.
- Result: at full size the biggest corpus wins even though it is not the highest quality; under
  the control MaCoCu-V2 wins in most cases (4/6 pairs against MaCoCu-V1, 3/4 against
  ParaCrawl, 5/6 against CCAligned).
- They defend random subsetting explicitly: a sophisticated selection method would advantage
  the larger corpora, and their goal is to evaluate corpora "as they are released".

**This is the result our `ours_matched_*` arms are a version of, and it controls the same axis
we originally did.** Our contribution is therefore not "size matters" — it is that pair-count
matching stops being size matching once record granularity differs by an order of magnitude.
That is additive to this literature, and we should present it that way rather than as a
correction of it.

## Supporting evidence for quality over quantity

- @ahmadi2025literary (IWSLT 2025), on our own languages: "corpus quality consistently
  outperforms quantity as a determinant of translation accuracy", with the small
  manually-aligned set giving the largest gains. Over 272,000 sentence pairs collected, 36,000+
  translations processed with Gemini-2.0-flash into synthetic data.
- @recipe2024parallel: as few as 10K high-quality parallel sentences help substantially.
- @dataselect2025: on Japanese-English, semantic selectors beat lexical and geometric ones, and
  a change of under 3% in the selected subset moved results substantially.
- @kreutzer2022quality (TACL) is the audit that established how much low-resource web-crawled
  data is mislabelled or not parallel at all.
- @qualitydoesmatter2024 gives per-corpus failure modes: untranslated pairs in CCMatrix,
  partial sentences in WikiMatrix, concatenated product lists in CCAligned.
- @khayrallah2018impact is the reference for noise types degrading NMT specifically.

## The counterweight

Size genuinely matters, and the honest framing is conditional: quality dominates at a fixed
budget and in low-resource regimes, while raw scale can compensate for noise when data is
abundant. @vannoord2025quality shows both halves of that in one table.

@pretrained2022hope adds a domain dimension: in-domain training data consistently beats
mismatched-domain data, and Common-Crawl-trained models often do better on domain-specific
test sets than on open-domain ones.

## Our measured numbers for this section

Pivot-side words per record, English side, measured across our arms:

| corpus | words/record |
|---|---|
| mined sentences (ours) | 13-15 |
| PARME human translations | 9.7-12.9 |
| XLEnt entity lists | 1.6-2.3 |
| translatewiki | 3.7-5.1 |
| FineTranslations documents | 149-199 |

So a pair-count match gave FineTranslations about 13x our text, and gave *us* about 6x XLEnt's.
Full table in `results/arms.json` and `dist/data_value/granularity/words_per_pair.txt`.
