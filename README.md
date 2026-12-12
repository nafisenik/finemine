# FineMine

Code and results for *LLMs Outperform Bitext Mining by Translating From Languages They
Cannot Write*.

The method: take a Wikipedia article written in an under-resourced language, have a language
model translate it into a high-resource pivot using the linked pivot article as evidence for
wording, then train a small model on the resulting pairs. The generated text lands on the
pivot side — the direction the model is actually good at — and the under-resourced side stays
text written by speakers. Five languages, two families: Bavarian, Alemannic and North Frisian
(West Germanic); Gilaki and Mazanderani (Caspian).

The current draft is `paper/main.pdf`.

## What is here

105 MB. Code, and every scored result the paper rests on. **No model weights** — the run tree
they come from is 2.9 TB and stays on the cluster.

| path | |
|---|---|
| `paper/main.pdf` | the current draft |
| `paper/tex-earlier/` | LaTeX source of an **earlier** version, with both bibliographies. The source for the current draft is not in this repo; see the note below. |
| `scripts/` | 53 scripts: the pipeline that builds the corpora, trains and scores |
| `analysis/` | 84 scripts that ran only on the cluster — per-table analyses and the queue/watchdog machinery |
| `configs/`, `tests/`, `docs/related_work/` | configuration, 539 unit tests, related-work notes |
| `verify.py` | re-derives the paper's numbers from `results/` and checks them |
| `results/results_export/` | **751 scored runs** in one place. `runs.jsonl` is canonical; `arms.json` defines every arm and says on which axis it was size-matched. Read its `README.md` before comparing two arms. |
| `results/runs/` | the raw run tree, models stripped: `scores.json`, `dev_curve.json` and `training_complete.json` for **763 runs** over 10 language pairs |
| `results/predictions/` | `predictions.jsonl.gz` per run — the actual model output with its input, reference and test source. 763 files, so any metric can be recomputed without retraining |
| `results/generator_directions/` | the generator scored in both directions, with its hypotheses |
| `results/forward_generation/` | the forward-direction control: the model writing the under-resourced side |
| `results/report.json` | the aggregated report, including the untrained-model floor |
| `results/prepare_manifest.json` | what went into every arm |
| `results/granularity/`, `gemma_rate_sweep/`, `cost.json`, `dump.json`, `arm_sizes.json`, `results.html`, `results_by_pair.pdf` | supporting measurements |
| `results/intro_counts.json` | the Section 1 corpus counts, reduced out of the corpora |

## Checking the numbers

```bash
python3 verify.py          # 167 checks, standard library only
python3 verify.py --show   # print each derived value next to the paper's
```

Every check passes. Two caveats on what that covers:

- It was written against the **earlier** draft. The numbers it checks all carry into the
  current one — Table 2 (generator directions), Table 3 (mined corpora), Table 6 (pooled
  data), the Section 1 counts — but the current draft's Tables 4, 5, 7 and 8 are not yet
  covered. Spot-checked by hand, they do reproduce: Table 4's LASER 33.97, BGE-M3 34.34 and
  FineMine 38.77 come straight from the `gga_laser`, `gga_bge_m3` and `ours_matched_gga` arms
  with matching word counts and length ratios, and the 37.07 untrained floor is in
  `results/report.json`.
- It found two errors in the earlier draft, both since corrected: a comparison quoting one
  rival's matched arm against a different rival, and a Table 6 cell that mixed training
  directions (24.96 from a both-directions model against rivals trained in one). The current
  draft carries the corrected 24.92 / +1.62.

`verify.py` pins the training direction and learning rate on both sides of every comparison,
which is what makes that second class of error visible rather than plausible.

## What is deliberately absent

| | size | where it lives |
|---|---|---|
| model weights and checkpoints | 2.9 TB | the cluster run tree, `dist/data_value/runs/**/{model,checkpoints}` |
| the training sets, test sets and baseline corpora | 4.7 GB | the project working directory, and published under `sigiranic/` |
| the generated corpus itself | 71 MB | same |

`results/runs/` mirrors the cluster run tree's directory layout exactly, so a run here lines
up with its checkpoint there by path.

## The LaTeX source

`paper/main.pdf` is ahead of `paper/tex-earlier/main.tex`: the current draft adds the
re-mining study with LASER and BGE-M3, the untrained-model floor across all ten pairs, the
FineTranslations split by source, and the metric-agreement table. Its source was not on the
machine this repo was built from, so only the compiled PDF is here. `paper/tex-earlier/`
still holds both bibliographies, which are current.

## Running the pipeline

```bash
python3 scripts/lang_audit_build.py        # the language survey
python3 scripts/build_eval_corpus.py       # test sets
python3 scripts/build_baseline_corpus.py   # every public corpus available per pair
python3 scripts/grounded_alignment.py      # generate the corpus
python3 scripts/data_value_experiment.py   # train and score every arm
python3 scripts/export_results.py          # collect into results_export
```

Training needs a GPU with `torch` and `transformers`. Generation needs an API key, read from
the environment via `--api-key-env` and never written into a config, manifest or release.
`verify.py` needs nothing but the standard library.

The cluster-side scripts in `analysis/` assume the run tree is present and mostly will not run
here; they are included because several of them produced numbers in the paper.

## Known gaps

- COMET-22 is a field on every run and populated on none. chrF++, BLEU and TER are reported.
- No paired bootstrap. The +1.62 on Gilaki–English in particular sits where significance
  should be established before the cell is read as a win.
- Contamination screening between training and test is case- and whitespace-normalised exact
  match; no near-duplicate pass.
- `train_seconds` comes from runs that shared a card; it is not a speed measurement.
- `gemma_lora` is a learning-rate sweep on Gilaki–English only, not a model column.
- No human evaluation.

## Licences

See `LICENCES.md`. The prediction and hypothesis files carry test-set text from eight upstream
sources, including one under GPL-3.0 and several share-alike, so this repository is private
and those terms apply to anything taken out of it.
