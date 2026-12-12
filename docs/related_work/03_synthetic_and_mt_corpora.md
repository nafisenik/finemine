# Machine-translated and LLM-generated corpora as training data

The question: does mined grounded data beat a large machine-translated corpus, and is the
wiki/non-wiki domain split already known?

## FineTranslations, which our arms are drawn from

@penedo2026finetranslations: over 1 trillion tokens, 500+ languages into English, produced by
translating FineWeb2 with Gemma3 27B. Cite as Penedo, Kydlicek, Kargaran and von Werra (2026).
Note that Kargaran is also the GlotLID author (@kargaran2023glotlid) and a co-author on
@lin2025construction, so three of our components come from overlapping groups.

Two facts from the dataset card that matter to us. First, records are **whole documents**,
which is the root of our size-matching problem: 149-199 English words per record against 13-15
for a mined sentence. Second, their own framing is that the corpus is for fine-tuning
translation models and for supplementing English pretraining — models trained on the
translated English performed comparably to models trained on original FineWeb.

## Two papers already train on it — check both

- @paralleldata2026: argues machine-translated web corpora make parallel data available at
  pretraining scale, and that standard multilingual pretraining samples source documents and
  their translations independently without using the parallel structure.
- @translationese2026: trains on English translated from 24 typologically diverse languages via
  FineTranslations. Caution they raise: translation *into* a high-resource language is more
  fluent, so their results approximate an upper bound on translated-data quality, and effects
  should be stronger into lower-resource targets. That is a direct caveat on our own
  `from_pivot` direction.

**Action: check whether either ablates source domain within FineTranslations.** If one does,
our block-30 result is anticipated and becomes a replication at matched words.

## Synthetic parallel data generation

- @scalinglowresource2025 (EMNLP 2025) is the closest synthetic-data prior art: a
  document-level synthetic parallel corpus made by forward-translating English Europarl into
  seven low-resource languages with GPT-4o, evaluated intrinsically and downstream, released as
  SynOPUS. They claim to be the first systematic study of a fully synthetic multi-way parallel
  corpus for low-resource languages. Crucially **blind** — Europarl source, no grounding
  evidence — which is exactly our `lin_blind` / `finetrans_clean` condition rather than ours.
- @topxgen2025 (Findings of EMNLP 2025): generate topic-diverse text in the low-resource
  language with Gemma-3-27B, then back-translate with NLLB-200-3.3B. Ten languages. Reports
  synthetic data comparable to professionally written text for in-context learning and
  fine-tuning. The generation direction is the reverse of ours.
- A grammar-book line of work extracts rules, examples and lexicons from descriptive grammars
  to generate corpora, with a seed-data-only control that isolates the synthetic contribution.
  Good control design to borrow.
- @backtranslationstillmatters2026 argues classical back-translation remains competitive
  against LLM generation — relevant to our `bt_only` and `ours_plus_bt` arms, whose quality is
  bounded by this experiment's own reverse models.

## Back-translation foundations

@sennrich2016backtranslation and @edunov2018understanding are the required citations for the
back-translation arms.

## The Bavarian arm

@lin2025construction is the source of `lin_blind`: 22,564 Bavarian-English-German parallel
documents, Bavarian Wikipedia translated with GPT-4. Their own contribution is orthogonal to
ours — they synthetically inflate the frequency of a Bavarian-specific construction (article
reduplication) to reduce translationese, and native speakers judged the output more natural.

So `lin_blind` versus `ours` is grounded-against-blind on the same source corpus, which is the
cleanest method comparison in the whole experiment. Note their dataset declares **no licence**,
so it stays reference-only in anything we publish.
