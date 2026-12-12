#!/usr/bin/env python3
"""Measure the generator's own translation quality in both directions, on human test data.

The arm experiments answer which *direction of generated data* trains a better model. They do
not answer how good the generator is at each direction, and the two can come apart: a model
could be much worse at writing Gilaki and still produce data that trains as well at small
sizes. Nothing in this project has ever measured the generator itself -- ``MODELS`` holds only
locally trained systems, with ``zeroshot`` being off-the-shelf NLLB -- so this does.

The method. The human test sets are parallel and are stored pivot-to-low throughout (``src`` is
the pivot side, ``trg`` the low-resource side), so one file supplies both directions over
identical content:

    low_to_pivot   source = trg (human low-resource),  reference = src (human pivot)
    pivot_to_low   source = src (human pivot),         reference = trg (human low-resource)

Same sentences, same model, same prompt shape. Direction is the only variable.

Two things make a naive reading of the result wrong, and both are handled here rather than
noted afterwards.

**Absolute chrF++ is not comparable across directions.** There is one reference, far more
legitimate ways to write Gilaki than Persian, and COMET-22 covers neither Gilaki nor Bavarian,
so no learned metric is available as a check. Reading "9.9 into Gilaki against 15.6 into
Persian" as a fact about the model partly reads the metric's own asymmetry. What is comparable
is a margin over a fixed baseline measured in the same direction, so ``--baseline`` takes
NLLB hypotheses for the same sentences and the report leads with the margin.

**The test set was itself produced in one direction.** ``data_value_experiment.py`` records the
consequence: references that are "human translations *of English originals*" mean scoring into
English "rewards whatever reconstructs the original wording, which is a different skill from
translating well". The eval corpus carries ``is_src_orig`` per record, and the two sources we
rely on disagree in a way that is useful: bar/nalibasid is ``True`` (English original) and
glk/gil1000 is ``False`` (Gilaki original), so they flatter opposite directions. Results are
therefore reported per test source and never pooled across them. An asymmetry that keeps its
sign on both is a property of the model; one that flips is a property of the test set.

Stages:

  plan   what would be scored and what it would cost. No model call, no spend.
  score  prompt the generator, store hypotheses, then score. Resumable.
  report score whatever hypotheses are already on disk. Free, and re-runnable.

Hypotheses are written before they are scored, so re-scoring with a different metric or a new
baseline never costs credit twice.

    python3 scripts/score_generator_directions.py plan  --languages glk --pivot fa
    python3 scripts/score_generator_directions.py score --languages glk --pivot fa \\
        --sample 300 --run gen_glk_fa --model gpt-6-sol
    python3 scripts/score_generator_directions.py report --run gen_glk_fa
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import grounded_alignment as ga

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist" / "generator_directions"
EVAL = ROOT / "dist" / "eval_corpus"

DIRECTIONS = ("low_to_pivot", "pivot_to_low")

SYSTEM = (
    "You are a professional translator. Translate from {source_language} into "
    "{target_language}.\n\n"
    "- Output exactly {count} numbered lines, one per input line, in the same order.\n"
    "- Each output line is `<number><TAB><translation>`.\n"
    "- Never merge, split, add or empty a line.\n"
    "- Write natural, idiomatic {target_language} in its own script and orthography.\n"
    "- Use {target_language} punctuation and its usual digit set.\n"
    "- Add no commentary, notes or markup.\n"
    "- If you cannot satisfy these rules, output exactly: ERROR: formatting rule violated\n\n"
    "About {target_language}:\n{target_language_brief}"
)

USER = ("Translate all {count} lines into {target_language} ({target_code}).\n"
        "Output only the {count} numbered lines.\n\n<SOURCE>\n{numbered}\n</SOURCE>")


def latest_eval() -> Path:
    """The newest published eval corpus build."""
    builds = sorted(p for p in EVAL.glob("eval_*") if (p / "languages").is_dir())
    if not builds:
        raise SystemExit(f"no eval corpus build under {EVAL}")
    return builds[-1] / "languages"


def test_records(language: str, pivot: str, *, split: str, build: Path) -> list[dict]:
    """Human test pairs for one language and pivot, with both sides present.

    Records are stored pivot-to-low, so a record is usable only when its ``sl`` is the pivot
    and its ``tl`` is the language. Anything else in the file belongs to another pivot.
    """
    path = build / f"{language}.jsonl"
    if not path.exists():
        raise SystemExit(f"no test data for {language}: expected {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("sl") != pivot or row.get("tl") != language:
            continue
        if row.get("split") != split:
            continue
        if not (row.get("src") or "").strip() or not (row.get("trg") or "").strip():
            continue
        rows.append(row)
    return rows


def by_source(rows: list[dict], keep: list[str] | None = None) -> dict[str, list[dict]]:
    """Group by test source. Never pooled: each was produced in its own direction.

    ``keep`` restricts to named sources, which is how a run is aimed at the subsets that
    actually settle the question. glk-en is the useful case: ``smol`` has English originals
    and ``gil1000`` has Gilaki originals, so the pair brackets the translationese confound
    inside one language and one pivot.
    """
    groups: dict[str, list[dict]] = {}
    for row in rows:
        source = row.get("source") or "unknown"
        if keep and source not in keep:
            continue
        groups.setdefault(source, []).append(row)
    return groups


def take_sample(rows: list[dict], size: int, seed: int) -> list[dict]:
    """A deterministic sample, ordered by id so a resumed run batches identically."""
    rows = sorted(rows, key=lambda r: str(r.get("id")))
    if size and len(rows) > size:
        rows = random.Random(seed).sample(rows, size)
        rows.sort(key=lambda r: str(r.get("id")))
    return rows


def sides(row: dict, direction: str) -> tuple[str, str]:
    """(source text, reference) for one record in one direction."""
    if direction == "low_to_pivot":
        return row["trg"], row["src"]
    return row["src"], row["trg"]


def languages_of(direction: str, language: str, pivot: str) -> tuple[str, str]:
    """(source code, target code) for one direction."""
    return (language, pivot) if direction == "low_to_pivot" else (pivot, language)


def batches(rows: list[dict], size: int) -> list[list[dict]]:
    return [rows[start:start + size] for start in range(0, len(rows), size)]


def chrf_pp(hypotheses: list[str], references: list[str]) -> float | None:
    """chrF++ -- chrF with word order 2, which is what the arm runs report."""
    try:
        import sacrebleu
    except ImportError:
        return None
    if not hypotheses:
        return None
    return sacrebleu.CHRF(word_order=2).corpus_score(hypotheses, [references]).score


def plan_rows(args, build: Path) -> list[dict]:
    """What each language, pivot, source and direction would cost. No model call."""
    report = []
    for language in args.languages:
        config = ga.language_config(language)
        pivots = args.pivots or config.get("target_languages") or []
        for pivot in pivots:
            groups = by_source(test_records(language, pivot, split=args.split,
                                            build=build), args.sources)
            for source, rows in sorted(groups.items()):
                picked = take_sample(rows, args.sample, args.seed)
                words = sum(len((r.get("src") or "").split())
                            + len((r.get("trg") or "").split()) for r in picked)
                orig = sorted({str(r.get("is_src_orig")) for r in picked})
                report.append({
                    "language": language, "pivot": pivot, "source": source,
                    "available": len(rows), "scoring": len(picked),
                    "is_src_orig": orig,
                    "requests": len(batches(picked, args.batch)) * len(DIRECTIONS),
                    # Both sides go across the wire once per direction, and output is about
                    # the length of input, so this counts each side twice overall.
                    "tokens_estimate": int(words * 1.4 * 2),
                })
    return report


def stage_plan(args) -> int:
    build = latest_eval()
    print(f"eval build: {build.parent.name}\n")
    rows = plan_rows(args, build)
    if not rows:
        print("nothing to score: no test records matched")
        return 1
    print(f"{'lang-pivot':12} {'source':20} {'avail':>6} {'score':>6} "
          f"{'reqs':>5} {'tokens':>9}  is_src_orig")
    for row in rows:
        print(f"{row['language'] + '-' + row['pivot']:12} {row['source']:20} "
              f"{row['available']:6,} {row['scoring']:6,} {row['requests']:5} "
              f"{row['tokens_estimate']:9,}  {','.join(row['is_src_orig'])}")
    print(f"\ntotal: {sum(r['requests'] for r in rows)} requests, "
          f"~{sum(r['tokens_estimate'] for r in rows):,} tokens")
    print("each source is reported separately: they were produced in different directions, "
          "so pooling them would hide the confound this measurement exists to control")
    return 0


def stage_score(args) -> int:
    build = latest_eval()
    languages = {p.stem: ga.load_json(p) for p in (ga.CONFIG / "languages").glob("*.json")}
    client = ga.ModelClient(provider=args.provider, model=args.model, base_url=args.base_url,
                            api_key_env=args.api_key_env, thinking=not args.no_thinking,
                            temperature=args.temperature, effort=args.effort)
    run_id = args.run or time.strftime("gen_%Y%m%dT%H%M%SZ", time.gmtime())
    output = DIST / run_id
    output.mkdir(parents=True, exist_ok=True)

    # Hypotheses are the expensive artefact, so they are written as they land and keyed by
    # batch. Re-running with the same --run re-does only what is missing, and `report` can
    # rescore them any number of times for free.
    store = output / "hypotheses.jsonl"
    done: set[str] = set()
    if store.exists():
        for line in store.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    if done:
        print(f"resuming {run_id}: {len(done)} batches already scored", flush=True)

    written = failed = 0
    for language in args.languages:
        config = ga.language_config(language)
        for pivot in (args.pivots or config.get("target_languages") or []):
            groups = by_source(test_records(language, pivot, split=args.split,
                                            build=build), args.sources)
            for source, rows in sorted(groups.items()):
                picked = take_sample(rows, args.sample, args.seed)
                for direction in DIRECTIONS:
                    source_code, target_code = languages_of(direction, language, pivot)
                    for index, batch in enumerate(batches(picked, args.batch)):
                        key = f"{language}|{pivot}|{source}|{direction}|{index}"
                        if key in done:
                            continue
                        texts = [sides(row, direction)[0] for row in batch]
                        values = {
                            "count": len(texts),
                            "source_language": languages[source_code]["name"],
                            "target_language": languages[target_code]["name"],
                            "target_code": target_code,
                            "target_language_brief": ga.language_brief(target_code, languages),
                            "numbered": ga.numbered(texts),
                        }
                        budget = 150 * len(texts) + 1024
                        try:
                            raw = client.complete(system=ga.render(SYSTEM, values),
                                                  user=ga.render(USER, values),
                                                  max_tokens=budget)
                        except ga.ModelError as error:
                            print(f"  [fail] {key}: {error}", flush=True)
                            failed += 1
                            continue
                        parsed = ga.parse_numbered(raw, len(texts))
                        if parsed is None:
                            print(f"  [fail] {key}: expected {len(texts)} numbered lines",
                                  flush=True)
                            failed += 1
                            continue
                        with store.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps({
                                "key": key, "language": language, "pivot": pivot,
                                "source": source, "direction": direction, "batch": index,
                                "ids": [row.get("id") for row in batch],
                                "is_src_orig": [row.get("is_src_orig") for row in batch],
                                "sources": texts,
                                "references": [sides(row, direction)[1] for row in batch],
                                "hypotheses": parsed,
                            }, ensure_ascii=False) + "\n")
                        done.add(key)
                        written += 1
                        print(f"  [ok]   {key}  {len(texts)} lines", flush=True)

    (output / "manifest.json").write_text(json.dumps({
        "run": run_id,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "provider": args.provider, "effort": args.effort,
        "thinking": not args.no_thinking, "temperature": args.temperature, "tools": [],
        "eval_build": build.parent.name, "split": args.split, "sample": args.sample,
        "batch": args.batch, "seed": args.seed,
        "languages": args.languages, "pivots": args.pivots,
        "batches_written_this_run": written, "batches_failed": failed,
        "batches_total": len(done),
        "measures": "the generator itself, not a trained system",
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[ok]   {run_id}: {written} batches written, {failed} failed, "
          f"{len(done)} total", flush=True)
    return stage_report(args)


def load_baseline(path: Path | None) -> dict[tuple[str, str, str], str]:
    """NLLB hypotheses for the same sentences, keyed by (direction, test source, record id).

    The anchor that makes the two directions comparable. Absolute chrF++ into Gilaki and into
    Persian are not on one scale; a margin over the same baseline in the same direction is.
    """
    if not path or not path.exists():
        return {}
    baseline = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for record_id, hypothesis in zip(row.get("ids") or [], row.get("hypotheses") or []):
            baseline[(row["direction"], row["source"], str(record_id))] = hypothesis
    return baseline


def stage_report(args) -> int:
    run_id = args.run
    if not run_id:
        runs = sorted(p.name for p in DIST.glob("gen_*"))
        if not runs:
            print(f"no runs under {DIST}")
            return 1
        run_id = runs[-1]
    store = DIST / run_id / "hypotheses.jsonl"
    if not store.exists():
        print(f"no hypotheses in {store}")
        return 1
    baseline = load_baseline(args.baseline)

    # (language, pivot, source, direction) -> parallel lists, plus the same split by whether
    # the pivot side was the original. A sign that survives both polarities is the model's;
    # one that flips belongs to the test set.
    buckets: dict[tuple, dict[str, list]] = {}
    for line in store.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["language"], row["pivot"], row["source"], row["direction"])
        bucket = buckets.setdefault(key, {"hyp": [], "ref": [], "base": [], "base_ref": []})
        for record_id, hypothesis, reference in zip(
                row.get("ids") or [], row["hypotheses"], row["references"]):
            bucket["hyp"].append(hypothesis)
            bucket["ref"].append(reference)
            anchor = baseline.get((row["direction"], row["source"], str(record_id)))
            if anchor is not None:
                bucket["base"].append(anchor)
                bucket["base_ref"].append(reference)

    print(f"run {run_id}, metric chrF++ (one reference)\n")
    header = (f"{'lang-pivot':11} {'test source':16} {'direction':14} {'n':>5} "
              f"{'model':>8} {'nllb':>8} {'margin':>8}")
    print(header)
    rows: dict[tuple, dict[str, float | None]] = {}
    for key in sorted(buckets):
        language, pivot, source, direction = key
        bucket = buckets[key]
        score = chrf_pp(bucket["hyp"], bucket["ref"])
        anchor = chrf_pp(bucket["base"], bucket["base_ref"]) if bucket["base"] else None
        margin = None if (score is None or anchor is None) else score - anchor
        rows[key] = {"score": score, "anchor": anchor, "margin": margin}
        def show(value, width=8):
            return f"{value:{width}.2f}" if isinstance(value, float) else "-".rjust(width)
        print(f"{language + '-' + pivot:11} {source:16} {direction:14} "
              f"{len(bucket['hyp']):5,} {show(score)} {show(anchor)} {show(margin)}")

    print("\nasymmetry per test source (low_to_pivot minus pivot_to_low):")
    pairs = sorted({(k[0], k[1], k[2]) for k in rows})
    for language, pivot, source in pairs:
        out = rows.get((language, pivot, source, "low_to_pivot"), {})
        into = rows.get((language, pivot, source, "pivot_to_low"), {})
        raw = (None if out.get("score") is None or into.get("score") is None
               else out["score"] - into["score"])
        anchored = (None if out.get("margin") is None or into.get("margin") is None
                    else out["margin"] - into["margin"])
        line = f"  {language}-{pivot} {source:16}"
        line += f" raw {raw:+.2f}" if raw is not None else " raw -"
        line += f"   anchored {anchored:+.2f}" if anchored is not None else "   anchored -"
        print(line)
    if not baseline:
        print("\nno baseline supplied, so only the raw column exists. Raw chrF++ is not "
              "comparable across directions: pass --baseline with NLLB hypotheses for the "
              "same records to get the anchored column, which is.")
    print("\nSources are never pooled. bar/nalibasid has English originals and glk/gil1000 "
          "has Gilaki originals, so they flatter opposite directions; an asymmetry that "
          "keeps its sign across both is the model's, not the test set's.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["plan", "score", "report"])
    parser.add_argument("--languages", nargs="+", default=[],
                        help="low-resource wiki codes, e.g. glk mzn bar")
    parser.add_argument("--pivots", "--pivot", nargs="+", dest="pivots",
                        help="default: the target languages in the language's own config")
    parser.add_argument("--split", default="test", choices=["test", "dev"])
    parser.add_argument("--sources", nargs="+",
                        help="restrict to named test sources, e.g. gil1000 smol. Aims a run "
                             "at the subsets that settle the question: for glk-en those two "
                             "have opposite is_src_orig, so they bracket translationese "
                             "inside one language and pivot")
    parser.add_argument("--sample", type=int, default=300,
                        help="records per test source per direction. 0 means all of them")
    parser.add_argument("--batch", type=int, default=50,
                        help="sentences per request, sent as numbered lines")
    parser.add_argument("--run", help="run id. Reuse it to resume or to report")
    parser.add_argument("--baseline", type=Path,
                        help="a hypotheses.jsonl of NLLB output for the same records, used "
                             "as the per-direction anchor")
    parser.add_argument("--provider", default="astra")
    parser.add_argument("--model", default="gpt-6-sol",
                        help="the generator to measure. Use the one that produced the arm "
                             "being discussed: gpt-6-sol for bar, als and frr, gpt-6-astra "
                             "for glk and mzn")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env")
    parser.add_argument("--effort", default="medium",
                        help="match the effort that produced the corpus for this language, "
                             "which was medium throughout. No tools are ever sent")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.stage != "report" and not args.languages:
        parser.error("--languages is required for plan and score")
    return {"plan": stage_plan, "score": stage_score, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
