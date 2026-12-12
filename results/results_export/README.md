# Results

Every scored run of the data-value experiment: 751 runs over 10 language pairs,
6 models and 46 arms, exported from the run tree that produced them.

No number here is recomputed. Each one is copied from the run that produced it, so if this
export and `dist/data_value/runs` ever disagree, the run tree is right and the exporter has a
bug.

## Files

| file | contents |
|---|---|
| `runs.jsonl` | One object per scored run. The canonical file; every other file is a view of it. |
| `runs.csv` | The same rows with the flat columns only, for spreadsheets. |
| `arms.json` | What each arm is, what it was size-matched against and **on which axis**, and its measured size per pair. |
| `models.json` | What each model identifier is. |
| `experiments.json` | The arms grouped by the question each was built to answer. |
| `by_language/<pair>.json` | The runs for one language pair. |
| `by_experiment/<name>.json` | The runs for one experiment group. |

Join on `run_id`, which is the run's own path in the tree:
`<pair>/<arm>/<model>/<direction>/<recipe path>`. It is unique and stable.

## Fields in `runs.jsonl`

| field | meaning |
|---|---|
| `run_id` | `<pair>/<arm>/<model>/<direction>/<recipe path>`. Unique; join on this. |
| `pair`, `language`, `pivot` | `glk-en` splits into source `glk` and pivot `en`. |
| `arm` | Which training set. Look it up in `arms.json` before comparing two arms. |
| `model`, `model_source` | Identifier and the checkpoint it was initialised from. |
| `direction` | What the model was **trained** on: `to_pivot`, `from_pivot`, or `both`. |
| `scored_direction` | Which side these numbers **measure**. Differs from `direction` only when `direction` is `both`, where one trained model is scored twice -- and then this is the only field separating the two rows. |
| `unit` | `sentence` or `paragraph`: what one training example was. |
| `recipe_path`, `recipe` | The training settings, as the raw path and parsed into named fields. `recipe.lora_learning_rate` is separate from `recipe.learning_rate`: the adapter runs record their rate under both names upstream, and comparing them on the wrong one silently groups every rate together. Anything the parser did not recognise is kept verbatim in `recipe.extra` rather than dropped. |
| `chrf_pp` | **chrF++** (sacrebleu, `word_order=2`). The metric this project reports. |
| `chrf` | Plain chrF (`word_order=0`). Two to three points higher than chrF++; do not mix them. |
| `bleu`, `ter`, `length_ratio` | The other sacrebleu metrics for the same hypotheses. |
| `comet22` | Present in every run and populated in none: COMET-22 is not yet run. Always `null`. |
| `test_pairs`, `test_sources` | How many test pairs, and which human test sets they came from. |
| `by_test_source` | The same metrics per test set. Worth reading: an arm can win overall and lose a source. |
| `train_pairs`, `train_examples` | Records in the training set, and examples after the unit is applied. |
| `train_pivot_words` | Words on the pivot side of the training set. The number the size caveat is about. |
| `train_seconds` | Wall-clock training time. Contended -- several runs shared a card -- so not a benchmark. |
| `effective_batch` | Examples per optimiser update. `null` where it was not recorded. |

## Two caveats

**1. "Matched size" means matched pair count, not matched text.** Arms named
`ours_matched_*` are cut to the comparison corpus's *record count*, and a record is not the
same amount of text in every corpus. On the English side a mined sentence is 13-15 words; a
FineTranslations record is a machine-translated FineWeb2 document at 149-199; an XLEnt record
is an entity name at 1.6-2.3. So a pair-count match gave FineTranslations about thirteen
times our text, and gave *us* about six times XLEnt's. `arms.json` records `match_axis` for
every arm -- `pair_count` or `pivot_words` -- and `train_pivot_words` in `runs.jsonl` lets
any comparison be re-checked directly. Arms named `*_wordmatched_*` and
`finetrans_nonwiki_matched_wiki` are matched on words.

Both versions are published on purpose. The pair-matched comparison answers "which resource
is more useful as it actually exists"; the word-matched one answers "which is more useful per
word". Reporting only the flattering one of the two would be a selection error either way.

**2. Equal words is not equal everything.** Where the two corpora also differ in
segmentation and in who did the translating -- as mined sentences and FineTranslations
paragraphs do -- a word budget removes one confound and leaves the others. The only
FineTranslations comparison with a single free variable is
`finetrans_nonwiki_matched_wiki` against `finetrans_wiki`: one corpus, one filter, one
translation system, the same paragraph granularity, equal pivot-side words, differing only in
which pages were crawled.

## Known gaps

- `comet22` is null everywhere.
- `gemma_lora` is a learning-rate sweep on `glk-en` only, not a model column.
- Contamination screening between training and test is whitespace- and case-normalised exact
  match. A near-duplicate pass has not been run.
- `train_seconds` comes from contended runs and is not a speed measurement.
