#!/usr/bin/env python3
"""Export every scored run of the data-value experiment as a joinable set of JSON files.

    python3 scripts/export_results.py [--work dist/data_value] [--out dist/results_export]

The run tree is one directory per (pair, arm, model, direction, recipe) holding a scores.json
and a training_complete.json. That is the right shape for a dispatcher claiming work with a
lock and the wrong shape for anybody trying to read the results: the recipe is encoded in
five path segments, the arm's size is in a different tree entirely, and what an arm *is* --
in particular what it was size-matched against, and on which axis -- is only in the source.

So this writes the same numbers in a form that can be joined:

  runs.jsonl        one object per scored run, with a stable run_id, the recipe parsed out of
                    the path, every metric, the per-test-source breakdown, and the training
                    metadata. The canonical file; everything else is a view of it.
  runs.csv          the same rows, flat, for spreadsheets. Nested fields are dropped, not
                    flattened, so the CSV never silently disagrees with the JSONL.
  arms.json         what each arm is, what it was matched against and on which axis, and its
                    measured size per pair in both pairs and pivot-side words.
  models.json       what each model identifier is.
  experiments.json  the arms grouped by the question they were built to answer.
  by_language/      one file per language pair.
  by_experiment/    one file per experiment group.
  README.md         every file and every field, and the two caveats that matter.

Nothing here recomputes a score. Every number is copied from the run that produced it, so a
disagreement between this export and dist/data_value/runs is a bug in this script and the run
tree wins.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

# The recipe lives in the directory name, one segment per setting. Mapping it back is why a
# reader should not have to parse paths: "sel-chrf/pat5/ep12/lr0.0003/ms3000" is five fields.
#
# Longest prefixes first. "loralr0.0005" happens not to start with "lr", so the two do not
# actually collide today, but a shorter prefix matching first is the obvious way for this
# table to start lying, and the order costs nothing.
RECIPE_SEGMENTS = [
    ("loralr", "lora_learning_rate", float),
    ("beams", "beams", int),
    ("unit_", "unit_variant", str),
    ("sel-", "select_on", str),
    ("pat", "patience", int),
    ("wu", "warmup_steps", int),
    ("ms", "max_steps", int),
    ("ls", "label_smoothing", float),
    ("lp", "length_penalty", float),
    ("lr", "learning_rate", float),
    ("ep", "epochs", float),
    ("do", "dropout", float),
    ("eb", "effective_batch", int),
]

# Segments that are a flag, not a setting with a value, so the "prefix plus a value" rule
# above cannot see them.
FLAG_SEGMENTS = {"gbl": "group_by_length"}

# A run trained on both directions at once is *scored* once per direction, and the scored
# direction is appended to the recipe path. It is the only thing distinguishing those two
# rows -- 138 of 751 runs -- so it is lifted into a field of its own rather than left to be
# dug out of `extra`.
DIRECTION_SEGMENTS = {"to_pivot", "from_pivot"}

MODELS = {
    "nllb600m": {
        "checkpoint": "facebook/nllb-200-distilled-600M",
        "kind": "seq2seq fine-tune",
        "note": "the workhorse: most arms were run here first because it is the cheapest "
                "model that still responds to data quality",
    },
    "nllb1b3": {
        "checkpoint": "facebook/nllb-200-1.3B",
        "kind": "seq2seq fine-tune",
        "note": "the strongest seq2seq column; the FineTranslations comparisons run here",
    },
    "marian": {
        "checkpoint": "Helsinki-NLP opus-mt, per pair",
        "kind": "seq2seq fine-tune",
        "note": "a much smaller older model, included so the data claims are not read off "
                "one architecture",
    },
    "llm_lora": {
        "checkpoint": "Qwen/Qwen3-4B",
        "kind": "decoder-only, LoRA rank 16 on q/k/v/o",
        "note": "the adapter path quarters the micro-batch and doubles accumulation for "
                "memory, so at a fixed step budget it sees half the examples a seq2seq arm "
                "does -- see effective_batch",
    },
    "gemma_lora": {
        "checkpoint": "google/gemma-3-12b-it",
        "kind": "decoder-only, LoRA rank 16 on q/k/v/o (0.178% trainable)",
        "note": "only a learning-rate sweep on glk-en was run, not a full column. Its "
                "hypotheses carry a reasoning channel that is stripped before scoring",
    },
    "zeroshot": {
        "checkpoint": "the base model, untrained",
        "kind": "no training",
        "note": "the floor: what the pretrained model scores before seeing any of this data",
    },
}

# Arms grouped by the question they exist to answer, rather than alphabetically. An arm can
# only appear once; where it serves two questions it is filed under the one it was built for.
EXPERIMENTS = [
    {
        "name": "mined_against_human",
        "question": "Is mined grounded data worth as much as human-written parallel data?",
        "arms": ["ours", "human", "ours_matched_human", "ours_plus_human"],
        "read_as": "`ours` against `human` is the headline comparison. `ours_matched_human` "
                   "is ours cut to human's pair count -- see the size_match caveat, because "
                   "our sentences are longer than the human ones in all four pairs that have "
                   "a human arm. `ours_plus_human` asks whether mined data still adds on top.",
    },
    {
        "name": "against_existing_public_data",
        "question": "Does mined data beat the training data a practitioner could already "
                    "download today?",
        "arms": ["public", "public_prose", "ours_matched_public", "ours_plus_public",
                 "baseline_all", "ours_matched_baseline_all", "baseline_translatewiki",
                 "ours_matched_baseline_translatewiki", "baseline_wikimatrix",
                 "ours_matched_baseline_wikimatrix", "baseline_wikimedia",
                 "ours_matched_baseline_wikimedia", "baseline_xlent",
                 "ours_matched_baseline_xlent", "baseline_tatoeba",
                 "ours_matched_baseline_tatoeba"],
        "read_as": "`baseline_all` is everything the gathered release holds, including "
                   "machine translations and entity lists; the named `baseline_*` arms are "
                   "its parts. `public_prose` excludes the entity lists and UI strings, "
                   "which is why `ours_matched_public` is matched against that and not "
                   "against `public`. XLEnt is an entity list at 1.6-2.3 words a record, so "
                   "its pair-count match is the most distorted in the table.",
    },
    {
        "name": "finetranslations",
        "question": "Does mined data beat a large machine-translated corpus, and does "
                    "Wikipedia or the open web train a better model?",
        "arms": ["finetrans_clean", "ours_matched_finetrans", "ours_plus_finetrans",
                 "baseline_finetranslations", "ours_matched_baseline_finetranslations",
                 "finetrans_wiki", "ours_matched_finetrans_wiki", "finetrans_nonwiki",
                 "ours_matched_finetrans_nonwiki", "finetrans_nonwiki_matched_wiki",
                 "finetrans_wordmatched", "finetrans_wordmatched_wiki",
                 "finetrans_wordmatched_nonwiki"],
        "read_as": "Two different questions share these arms, and only one of them is "
                   "cleanly answerable. FineTranslations records are machine-translated "
                   "FineWeb2 documents averaging 149-199 English words against 13-15 for a "
                   "mined sentence, so every `ours_matched_finetrans*` cell is matched on "
                   "pair count and gave FineTranslations roughly thirteen times the text; "
                   "those comparisons also vary segmentation and human-against-machine "
                   "provenance at once, so no size control repairs them. "
                   "`finetrans_nonwiki_matched_wiki` against `finetrans_wiki` is the "
                   "comparison with a single free variable: same corpus, filter, translator "
                   "and paragraph granularity, equal pivot-side words, differing only in "
                   "which pages were crawled.",
    },
    {
        "name": "corpus_scale",
        "question": "How much does more mined data buy?",
        "arms": ["ours_scale_1000", "ours_scale_5000", "ours_scale_20000", "ours_scale_all"],
        "read_as": "The same pipeline at increasing document counts, so the curve is a "
                   "property of the data rather than of the model.",
    },
    {
        "name": "pivots_and_pooling",
        "question": "Does pooling across pivot languages or across source languages help?",
        "arms": ["ours_multipivot", "ours_multilingual"],
        "read_as": "`ours_multipivot` pools a language's pivots; `ours_multilingual` pools "
                   "several source languages into one model.",
    },
    {
        "name": "back_translation",
        "question": "How does mined data compare with back-translated monolingual text?",
        "arms": ["bt_only", "ours_plus_bt"],
        "read_as": "The back-translations were produced by the reverse models trained here, "
                   "so their quality is bounded by this experiment's own weakest column.",
    },
    {
        "name": "other_alignment_implementations",
        "question": "How do other implementations of the same alignment idea compare?",
        "arms": ["lin_blind", "ours_matched_lin", "gga_blind", "ours_matched_gga",
                 "gga_laser", "gga_bge_m3", "gga_variant_a", "gga_variant_b",
                 "paired_ours", "paired_gga"],
        "read_as": "`lin_*` is a linguist-built alignment. The `gga_*` arms are a "
                   "concurrent, independently written implementation of the same idea, "
                   "recorded here as a reference point rather than as a competitor. "
                   "`paired_*` restricts both sides to the documents they have in common.",
    },
]


def load_json(path: pathlib.Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def parse_recipe(segments) -> tuple:
    """Turn the recipe path segments into named settings and the scored direction.

    Returns ``(recipe, scored_direction)``. Unrecognised segments are kept verbatim under
    ``extra`` rather than dropped: a segment this script does not know about means a new flag
    was added upstream, and silently losing it would make two different runs look identical.
    """
    out: dict = {}
    extra = []
    scored_direction = None
    for segment in segments:
        if segment in DIRECTION_SEGMENTS:
            scored_direction = segment
            continue
        if segment in FLAG_SEGMENTS:
            out[FLAG_SEGMENTS[segment]] = True
            continue
        for prefix, field, cast in RECIPE_SEGMENTS:
            if segment.startswith(prefix) and len(segment) > len(prefix):
                rest = segment[len(prefix):]
                try:
                    out[field] = cast(rest)
                except ValueError:
                    out[field] = rest
                break
        else:
            extra.append(segment)
    if extra:
        out["extra"] = extra
    return out, scored_direction


def pivot_words(row: dict) -> int:
    return len((row.get("pivot") or "").split())


def measure_arms(work: pathlib.Path) -> dict:
    """Pairs and pivot-side words for every arm on disk, keyed (pair, arm).

    Both numbers are needed because the whole experiment turns on them disagreeing: an arm
    matched to another arm's *pair count* can hold many times its text.
    """
    sizes: dict = {}
    root = work / "arms"
    if not root.exists():
        return sizes
    for train in sorted(root.glob("*/*/train.jsonl")):
        pair, arm = train.parts[-3], train.parts[-2]
        count = words = 0
        with train.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                count += 1
                words += pivot_words(row)
        sizes[(pair, arm)] = {"pairs": count, "pivot_words": words}
    return sizes


def collect(work: pathlib.Path, sizes: dict) -> list:
    runs_root = work / "runs"
    rows = []
    for scores_path in sorted(runs_root.rglob("scores.json")):
        parts = scores_path.relative_to(runs_root).parts
        if len(parts) < 5:
            continue
        pair, arm, model, direction = parts[0], parts[1], parts[2], parts[3]
        recipe_segments = list(parts[4:-1])
        scores = load_json(scores_path)
        meta = {}
        complete = scores_path.parent / "training_complete.json"
        if complete.exists():
            try:
                meta = load_json(complete)
            except ValueError:
                meta = {}
        size = sizes.get((pair, arm), {})
        recipe, scored_direction = parse_recipe(recipe_segments)
        row = {
            # Stable and unique: the run tree's own path. Join on this.
            "run_id": "/".join(parts[:-1]),
            "pair": pair,
            "language": scores.get("language"),
            "pivot": scores.get("pivot"),
            "arm": arm,
            "model": model,
            "model_source": scores.get("model_source"),
            # `direction` is what the model was trained on; `scored_direction` is which side
            # these numbers measure. They differ only for direction="both", where one trained
            # model is scored twice -- and then scored_direction is the only field separating
            # the two rows.
            "direction": direction,
            "scored_direction": scored_direction or direction,
            "unit": scores.get("unit"),
            "recipe_path": "/".join(recipe_segments),
            "recipe": recipe,
            "recipe_source": scores.get("recipe_source"),
            # chrf2pp is chrF++ (word_order=2); chrf2 is plain chrF (word_order=0). Both are
            # exported under names that say which, because a file holding both invites the
            # wrong one being quoted -- which happened during this project.
            "chrf_pp": scores.get("chrf2pp"),
            "chrf": scores.get("chrf2"),
            "bleu": scores.get("bleu"),
            "ter": scores.get("ter"),
            "comet22": scores.get("comet22"),
            "length_ratio": scores.get("length_ratio"),
            "test_pairs": scores.get("test_pairs"),
            "test_sources": scores.get("test_sources"),
            "by_test_source": scores.get("by_test_source"),
            "train_pairs": meta.get("train_pairs"),
            "train_examples": meta.get("examples"),
            "train_pivot_words": size.get("pivot_words"),
            "train_seconds": meta.get("seconds"),
            "effective_batch": meta.get("effective_batch"),
            "gradient_checkpointing": meta.get("gradient_checkpointing"),
            "group_by_length": meta.get("group_by_length"),
        }
        rows.append(row)
    return rows


def arm_table(sizes: dict, rows: list) -> dict:
    """Arm definitions joined to their measured size in every pair they exist for."""
    try:
        import data_value_experiment as dve
        declared = dve.ARMS
    except Exception as error:                       # the arms tree is still readable alone
        print("warning: could not import ARMS (%s); exporting sizes only" % error)
        declared = {}
    scored = {}
    for row in rows:
        scored.setdefault(row["arm"], set()).add(row["pair"])
    out = {}
    for arm in sorted(set(list(declared) + list(scored))):
        spec = declared.get(arm) or {}
        match_axis = None
        matched_against = None
        if spec.get("match_size_of"):
            match_axis, matched_against = "pair_count", spec["match_size_of"]
        elif spec.get("match_words_of"):
            match_axis, matched_against = "pivot_words", spec["match_words_of"]
        entry = {
            "sources": spec.get("sources"),
            "description": spec.get("why"),
            # Which control the arm actually applies. The single most misreadable thing in
            # these results: "matched size" means matched pair count unless this says
            # pivot_words, and a pair is not the same amount of text in every corpus.
            "match_axis": match_axis,
            "matched_against": matched_against,
            "declared_in_code": arm in declared,
            "scored_for_pairs": sorted(scored.get(arm, [])),
            "size_by_pair": {},
        }
        for (pair, name), size in sorted(sizes.items()):
            if name == arm:
                entry["size_by_pair"][pair] = size
        out[arm] = entry
    return out


def write_jsonl(path: pathlib.Path, rows: list) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: pathlib.Path, rows: list) -> None:
    """The flat columns only.

    Nested fields (recipe, by_test_source, test_sources) are deliberately absent rather than
    squashed into a string: a CSV that half-encodes them would be parsed by somebody, and
    whatever they got would disagree with runs.jsonl.
    """
    skip = {"recipe", "by_test_source", "test_sources"}
    columns = [key for key in rows[0] if key not in skip] if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})


def write_json(path: pathlib.Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")


README = """# Results

Every scored run of the data-value experiment: {runs} runs over {pairs} language pairs,
{models} models and {arms} arms, exported from the run tree that produced them.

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
"""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", default="dist/data_value")
    parser.add_argument("--out", default="dist/results_export")
    args = parser.parse_args(argv)

    work = pathlib.Path(args.work)
    out = pathlib.Path(args.out)
    if not (work / "runs").exists():
        raise SystemExit("no run tree at %s/runs" % work)

    print("measuring arm sizes...", flush=True)
    sizes = measure_arms(work)
    print("  %d arm/pair combinations on disk" % len(sizes), flush=True)

    print("collecting runs...", flush=True)
    rows = collect(work, sizes)
    if not rows:
        raise SystemExit("no scored runs found")
    print("  %d scored runs" % len(rows), flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "by_language").mkdir(exist_ok=True)
    (out / "by_experiment").mkdir(exist_ok=True)

    write_jsonl(out / "runs.jsonl", rows)
    write_csv(out / "runs.csv", rows)
    write_json(out / "arms.json", arm_table(sizes, rows))
    write_json(out / "models.json", MODELS)

    pairs = sorted({row["pair"] for row in rows})
    for pair in pairs:
        subset = [row for row in rows if row["pair"] == pair]
        write_json(out / "by_language" / (pair + ".json"),
                   {"pair": pair, "runs": len(subset),
                    "arms": sorted({r["arm"] for r in subset}),
                    "models": sorted({r["model"] for r in subset}),
                    "results": subset})

    # Every scored arm must land in exactly one group, or a reader browsing by_experiment/
    # would quietly not see it. Anything unfiled goes to a named group rather than nowhere.
    filed = {arm for group in EXPERIMENTS for arm in group["arms"]}
    scored_arms = {row["arm"] for row in rows}
    unfiled = sorted(scored_arms - filed)
    groups = [dict(group) for group in EXPERIMENTS]
    if unfiled:
        print("  %d scored arm(s) not in any experiment group: %s"
              % (len(unfiled), ", ".join(unfiled)), flush=True)
        groups.append({"name": "ungrouped", "question": "Arms not yet filed under a group.",
                       "arms": unfiled,
                       "read_as": "These were scored but have no group in export_results.py. "
                                  "Treat the grouping as incomplete, not the runs."})
    for group in groups:
        subset = [row for row in rows if row["arm"] in group["arms"]]
        payload = dict(group)
        payload["runs"] = len(subset)
        payload["arms_with_runs"] = sorted({r["arm"] for r in subset})
        payload["arms_without_runs"] = sorted(set(group["arms"]) - scored_arms)
        payload["results"] = subset
        write_json(out / "by_experiment" / (group["name"] + ".json"), payload)
    write_json(out / "experiments.json",
               [{key: value for key, value in group.items() if key != "results"}
                for group in groups])

    (out / "README.md").write_text(
        README.format(runs=len(rows), pairs=len(pairs),
                      models=len({row["model"] for row in rows}),
                      arms=len(scored_arms)),
        encoding="utf-8")

    print("\nwrote %s" % out)
    for path in sorted(out.rglob("*")):
        if path.is_file():
            print("  %-44s %9d bytes" % (path.relative_to(out), path.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
