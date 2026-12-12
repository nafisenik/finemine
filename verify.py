#!/usr/bin/env python3
"""Re-derive every number in the paper from the files in this folder and check it.

Nothing here is recomputed from model outputs: the runs were scored once, by
`scripts/evaluate_translation.py`, and exported verbatim. This script only reads
`results/results_export/runs.jsonl`, reduces it the way each table and figure in the paper does, and
compares the result with the value the paper prints. A disagreement means either the paper
has a transcription error or the reduction here is wrong -- in both cases the run tree is
right.

    python3 verify.py            # check every table and figure
    python3 verify.py --show     # also print the derived values

Needs nothing but the standard library.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "results_export" / "runs.jsonl"

TOL = 0.005  # the paper prints two decimals, so this is exact agreement


# --- what the paper prints -------------------------------------------------------------
# Figure 1: (mined, ours) for every mined-corpus comparison. Keyed by the arm pair so the
# derivation below cannot silently match a point to the wrong corpus.
FIG1 = {
    "wikimatrix": [
        ("bar-de", "nllb1b3", 33.16, 58.41),
        ("bar-de", "nllb600m", 33.72, 58.92),
        ("bar-de", "llm_lora", 35.44, 55.85),
        ("bar-en", "nllb1b3", 21.89, 47.43),
        ("bar-en", "nllb600m", 21.07, 42.88),
        ("bar-en", "llm_lora", 19.36, 42.88),
        ("bar-en", "marian", 22.47, 38.66),
    ],
    "wikimedia": [
        ("mzn-fa", "llm_lora", 20.28, 28.21),
        ("mzn-fa", "nllb600m", 22.09, 31.02),
        ("mzn-fa", "nllb1b3", 23.85, 32.89),
        ("bar-en", "marian", 31.55, 33.93),
        ("bar-en", "llm_lora", 35.33, 38.95),
        ("bar-en", "nllb600m", 35.60, 37.20),
        ("bar-en", "nllb1b3", 38.30, 42.39),
        ("bar-de", "llm_lora", 41.43, 48.79),
        ("bar-de", "nllb600m", 42.51, 49.59),
        ("bar-de", "nllb1b3", 43.21, 48.41),
    ],
    "xlent": [
        ("bar-de", "llm_lora", 9.41, 55.61),
        ("bar-en", "marian", 11.80, 41.22),
        ("bar-en", "nllb600m", 13.79, 43.87),
        ("bar-de", "nllb600m", 15.72, 54.05),
        ("bar-en", "llm_lora", 15.74, 43.55),
        ("bar-en", "nllb1b3", 19.71, 48.12),
        ("bar-de", "nllb1b3", 23.43, 53.88),
    ],
}

# Figure 1's markers: filled where our matched corpus holds no more pivot-side words than
# the rival, open where pair matching hands us more. The caption's counts and ranges.
FIG1_MARKERS = {"filled": 13, "open": 11, "filled_lo": 0.38, "filled_hi": 0.88,
                "wikimatrix_bar_en": 1.33, "xlent_lo": 5.72, "xlent_hi": 7.60}

# Table 3, WikiMatrix in full.
TAB_MINING = [
    ("bar-de", "nllb1b3", 33.16, 58.41),
    ("bar-de", "nllb600m", 33.72, 58.92),
    ("bar-de", "llm_lora", 35.44, 55.85),
    ("bar-en", "nllb1b3", 21.89, 47.43),
    ("bar-en", "nllb600m", 21.07, 42.88),
    ("bar-en", "llm_lora", 19.36, 42.88),
    ("bar-en", "marian", 22.47, 38.66),
]

# Table 4: pooled public data against ours, NLLB-1.3B, into the pivot, with the size ratio
# the last column prints. Every row is a model trained in the one direction it is scored in.
TAB_ALL = [
    ("frr-en", 24.33, 44.30, 0.06),
    ("bar-de", 46.45, 61.34, 0.52),
    ("mzn-fa", 24.20, 38.13, 0.22),
    ("mzn-en", 16.29, 24.84, 0.08),
    ("bar-en", 47.23, 51.61, 8.43),
    ("glk-en", 23.30, 24.92, 4.04),
    ("als-en", 62.60, 60.81, 5.51),
]

# Section 5.2 prose: the two further mined corpora on bar--en, each against the arm cut to
# its own size. Quoting one rival's matched arm against another is the error this catches.
PROSE_MINED = [
    ("bar-en", "nllb1b3", "baseline_xlent", 19.71),
    ("bar-en", "nllb1b3", "ours_matched_baseline_xlent", 48.12),
    ("bar-en", "nllb1b3", "baseline_wikimedia", 38.30),
    ("bar-en", "nllb1b3", "ours_matched_baseline_wikimedia", 42.39),
]

# Section 5.3 prose: FineTranslations whole, and its Wikipedia half.
TAB_FINETRANS = [
    ("bar-en", "baseline_finetranslations", 56.89),
    ("als-en", "baseline_finetranslations", 62.56),
    ("bar-en", "finetrans_wiki", 51.97),
    ("als-en", "finetrans_wiki", 61.41),
]

# Section 5.1 prose: the Gilaki--English sweep spread on the `ours` arm, and the run the
# paper tabulates -- the one at the selected setting, not the best of the sweep.
SWEEP_GLK = (18.90, 24.99, 24.92)
SELECTED_RECIPE = "sel-chrf/pat5/ep12/lr0.0003/ms3000"

# Section 1: the five languages' resource situation, from the baseline corpus rather than
# from any run. `human` is the two provenance types counted as written by people.
FIVE = ["bar", "als", "frr", "glk", "mzn"]
HUMAN_TYPES = {"human_prose", "crowd_sentences"}
INTRO_RECORDS = 468_840
INTRO_HUMAN = 235
INTRO_MINED = {"frr": 80, "glk": 694, "als": 2825, "mzn": 3266, "bar": 4872}
INTRO_ARTICLES = {"frr": 18_723, "bar": 23_542, "als": 29_141, "glk": 47_607, "mzn": 63_403}
INTRO_ZERO_HUMAN = ["glk", "mzn"]

# Table 2, from the generator-direction reports rather than the run tree.
TAB_DIRECTIONS = [
    ("bar-de", "tatoeba_challenge", 78, 68.20, 42.95),
    ("bar-en", "nalibasid", 200, 61.17, 36.14),
    ("bar-en", "tatoeba_challenge", 97, 63.72, 34.26),
    ("bar-en", "maibaam", 59, 67.87, 38.38),
    ("als-de", "tatoeba_challenge", 72, 82.39, 63.55),
    ("als-de", "xsid", 200, 56.06, 43.07),
    ("als-en", "ntrex", 200, 67.62, 47.23),
    ("als-en", "tatoeba_challenge", 200, 81.33, 55.59),
    ("als-en", "xsid", 200, 62.54, 44.58),
    ("frr-de", "tatoeba_challenge", 200, 80.64, 21.69),
    ("frr-en", "tatoeba_challenge", 197, 66.42, 22.58),
    ("glk-en", "gil1000", 300, 45.32, 11.88),
    ("glk-en", "smol", 300, 38.32, 21.88),
    ("mzn-en", "parme", 200, 29.45, 16.35),
    ("mzn-fa", "parme", 200, 43.66, 24.67),
]


# --- derivation ------------------------------------------------------------------------
def load_runs() -> list[dict]:
    with RUNS.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rate(run: dict) -> float | None:
    """The learning rate actually used. Adapter runs record it under a second name, and
    reading only `learning_rate` silently groups every adapter rate together."""
    recipe = run.get("recipe") or {}
    return recipe.get("learning_rate") or recipe.get("lora_learning_rate")


def pick(runs, *, pair, model, arm, direction="to_pivot", lr=None, trained=None,
         recipe=None):
    """The single run for one cell. Raises if the cell is not unique, because a silent
    `max` over several runs is how a sweep run ends up in a results table.

    `trained` filters on the direction the model was *trained* in, which is not the same as
    the direction it is scored in: a model trained on both directions and scored into the
    pivot is a different system from one trained only into the pivot, and comparing the two
    across a table row is a confound rather than a result."""
    hits = [r for r in runs
            if r["pair"] == pair and r["model"] == model and r["arm"] == arm
            and r["scored_direction"] == direction
            and (lr is None or rate(r) == lr)
            and (trained is None or r["direction"] == trained)
            and (recipe is None or r["recipe_path"] == recipe)]
    if not hits:
        raise LookupError(f"no run for {pair}/{model}/{arm}/{direction} lr={lr}")
    if len(hits) > 1:
        rates = sorted({rate(r) for r in hits})
        raise LookupError(
            f"{len(hits)} runs for {pair}/{model}/{arm}/{direction}: rates {rates}. "
            f"Pass lr= to disambiguate.")
    return hits[0]


def check(report, label, want, got):
    ok = got is not None and abs(want - got) <= TOL
    report.append((ok, label, want, got))
    return ok


def paired(runs, report, mined_arm, ours_arm, cells, prefix):
    """Both sides of one comparison, asserting they share a learning rate."""
    for pair, model, want_mined, want_ours in cells:
        try:
            a = pick(runs, pair=pair, model=model, arm=mined_arm)
            b = pick(runs, pair=pair, model=model, arm=ours_arm)
        except LookupError as exc:
            report.append((False, f"{prefix} {pair}/{model}", None, str(exc)))
            continue
        if rate(a) != rate(b):
            report.append((False, f"{prefix} {pair}/{model} shared lr",
                           rate(a), rate(b)))
        check(report, f"{prefix} {pair}/{model} mined", want_mined, a["chrf_pp"])
        check(report, f"{prefix} {pair}/{model} ours", want_ours, b["chrf_pp"])


def verify(show: bool) -> int:
    runs = load_runs()
    report: list[tuple] = []

    check(report, "total runs", 751, len(runs))
    check(report, "arms", 46, len({r["arm"] for r in runs}))

    # Figure 1 and Table 3.
    for source, cells in FIG1.items():
        paired(runs, report,
               f"baseline_{source}", f"ours_matched_baseline_{source}",
               cells, f"fig1/{source}")
    paired(runs, report, "baseline_wikimatrix", "ours_matched_baseline_wikimatrix",
           TAB_MINING, "tab3")

    # Figure 1's markers: the word ratio behind every point.
    filled, open_, by_source = [], [], {}
    for source in FIG1:
        for mined in (r for r in runs if r["arm"] == f"baseline_{source}"
                      and r["scored_direction"] == "to_pivot"):
            ours = pick(runs, pair=mined["pair"], model=mined["model"],
                        arm=f"ours_matched_baseline_{source}")
            ratio = ours["train_pivot_words"] / mined["train_pivot_words"]
            (filled if ratio <= 1.0 else open_).append(ratio)
            by_source.setdefault(source, []).append((mined["pair"], ratio))
    check(report, "fig1 filled markers", FIG1_MARKERS["filled"], len(filled))
    check(report, "fig1 open markers", FIG1_MARKERS["open"], len(open_))
    check(report, "fig1 filled ratio min", FIG1_MARKERS["filled_lo"],
          round(min(filled), 2) if filled else None)
    check(report, "fig1 filled ratio max", FIG1_MARKERS["filled_hi"],
          round(max(filled), 2) if filled else None)
    wm_bar_en = [r for p, r in by_source["wikimatrix"] if p == "bar-en"]
    check(report, "fig1 wikimatrix bar-en ratio", FIG1_MARKERS["wikimatrix_bar_en"],
          round(max(wm_bar_en), 2) if wm_bar_en else None)
    xl = [r for _, r in by_source["xlent"]]
    check(report, "fig1 xlent ratio min", FIG1_MARKERS["xlent_lo"], round(min(xl), 2))
    check(report, "fig1 xlent ratio max", FIG1_MARKERS["xlent_hi"], round(max(xl), 2))

    # Table 4: the full corpus against the pool, unmatched. Both sides are trained in the
    # one direction they are scored in -- `trained=` is what holds that fixed.
    for pair, want_pool, want_ours, want_ratio in TAB_ALL:
        try:
            pool = pick(runs, pair=pair, model="nllb1b3", arm="baseline_all",
                        trained="to_pivot", recipe=SELECTED_RECIPE)
            ours = pick(runs, pair=pair, model="nllb1b3", arm="ours",
                        trained="to_pivot", recipe=SELECTED_RECIPE)
        except LookupError as exc:
            report.append((False, f"tab4 {pair}", None, str(exc)))
            continue
        check(report, f"tab4 {pair} pooled", want_pool, pool["chrf_pp"])
        check(report, f"tab4 {pair} ours", want_ours, ours["chrf_pp"])
        check(report, f"tab4 {pair} size ratio", want_ratio,
              round(pool["train_pivot_words"] / ours["train_pivot_words"], 2))

    # Section 5.2 prose, and FineTranslations whole and split.
    for pair, model, arm, want in PROSE_MINED:
        check(report, f"prose {pair}/{arm}", want,
              pick(runs, pair=pair, model=model, arm=arm)["chrf_pp"])
    for pair, arm, want in TAB_FINETRANS:
        try:
            run = pick(runs, pair=pair, model="nllb1b3", arm=arm)
        except LookupError as exc:
            report.append((False, f"finetrans {pair}/{arm}", None, str(exc)))
            continue
        check(report, f"finetrans {pair}/{arm}", want, run["chrf_pp"])

    # The sweep spread on the one pair that carries it.
    sweep = [r["chrf_pp"] for r in runs
             if r["pair"] == "glk-en" and r["model"] == "nllb1b3"
             and r["arm"] == "ours" and r["scored_direction"] == "to_pivot"]
    lo, hi, used = SWEEP_GLK
    check(report, "glk-en sweep min", lo, min(sweep) if sweep else None)
    check(report, "glk-en sweep max", hi, max(sweep) if sweep else None)
    check(report, "glk-en tabulated", used,
          next((r["chrf_pp"] for r in runs
                if r["pair"] == "glk-en" and r["model"] == "nllb1b3"
                and r["arm"] == "ours" and r["scored_direction"] == "to_pivot"
                and r["recipe_path"] == SELECTED_RECIPE), None))

    # Table 2 comes from the generator reports, not the run tree.
    direction_rows = {}
    for run_dir in sorted((HERE / "results" / "generator_directions").iterdir()):
        text = (run_dir / "report.txt")
        if not text.exists():
            continue
        for line in text.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5 or parts[2] not in ("low_to_pivot", "pivot_to_low"):
                continue
            direction_rows[(parts[0], parts[1], parts[2])] = (int(parts[3]),
                                                              float(parts[4]))
    for pair, source, want_n, want_to, want_from in TAB_DIRECTIONS:
        hit_to = direction_rows.get((pair, source, "low_to_pivot"))
        hit_from = direction_rows.get((pair, source, "pivot_to_low"))
        if not hit_to or not hit_from:
            report.append((False, f"tab2 {pair}/{source}", None, "missing from reports"))
            continue
        check(report, f"tab2 {pair}/{source} n", want_n, hit_to[0])
        check(report, f"tab2 {pair}/{source} ->piv", want_to, hit_to[1])
        check(report, f"tab2 {pair}/{source} ->low", want_from, hit_from[1])

    # Section 1. The corpora themselves are not kept here -- they are 4.7 GB and the paper
    # only quotes counts over them -- so these checks read the counts reduced out of them by
    # `scripts/extract_intro_counts.py`. That script is the one place the reduction happens;
    # re-run it against the releases named in the file to confirm the counts still hold.
    counts_file = HERE / "results" / "intro_counts.json"
    if counts_file.is_file():
        counts = json.loads(counts_file.read_text())
        per = counts["languages"]
        # The definition behind "written by people" has to be the paper's, not whatever the
        # extraction happened to use.
        check(report, "intro human-type definition", 0,
              0 if set(counts["human_corpus_types"]) == HUMAN_TYPES else 1)
        for code in FIVE:
            check(report, f"intro {code} mined pairs", INTRO_MINED[code],
                  per[code]["wikimedia_mined_pairs"])
            check(report, f"intro {code} articles", INTRO_ARTICLES[code],
                  per[code]["finewiki_articles"])
            if code in INTRO_ZERO_HUMAN:
                check(report, f"intro {code} zero human", 0,
                      per[code]["human_written_records"])
        check(report, "intro five-language records", INTRO_RECORDS,
              counts["five_language_public_records"])
        check(report, "intro human-written records", INTRO_HUMAN,
              counts["five_language_human_written_records"])
        # the counts file must also be internally consistent with its own per-language rows
        check(report, "intro records sum to the total", counts["five_language_public_records"],
              sum(per[c]["public_records"] for c in FIVE))
        check(report, "intro human sum to the total",
              counts["five_language_human_written_records"],
              sum(per[c]["human_written_records"] for c in FIVE))
    else:
        report.append((False, "intro counts", None,
                       "results/intro_counts.json is missing"))

    # The size claims the captions make.
    wm = pick(runs, pair="bar-de", model="nllb1b3", arm="baseline_wikimatrix")
    om = pick(runs, pair="bar-de", model="nllb1b3", arm="ours_matched_baseline_wikimatrix")
    check(report, "tab3 caption mined words", 583183, wm["train_pivot_words"])
    check(report, "tab3 caption ours words", 512732, om["train_pivot_words"])

    failed = [row for row in report if not row[0]]
    if show:
        for ok, label, want, got in report:
            flag = "ok  " if ok else "FAIL"
            print(f"{flag} {label:44} paper={want} derived={got}")
    print(f"\n{len(report) - len(failed)}/{len(report)} checks agree with the paper")
    for _, label, want, got in failed:
        print(f"  FAIL {label}: paper={want} derived={got}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="print every check, not just failures")
    args = parser.parse_args()
    return verify(args.show)


if __name__ == "__main__":
    raise SystemExit(main())
