"""Add the rebuild scripts and the selected-language list to a staged audit release.

The audit release that ``lang_audit_build.py`` writes carries the result and the catalogue
snapshots it was joined from, which is enough to check a number but not enough to rebuild
one. This adds the code -- every script in the pipeline, the curated benchmark config and
the test suite -- plus ``selected_languages.json``: the languages the audit selected, with
the pivots chosen for each and how much evaluation and baseline data each one actually got.

That last part cannot come from the audit alone. The audit says a language passes the gates;
the eval and baseline releases say what was found for it. Both are read here so the
published list reports the selection *and* its outcome, including the five languages that
passed the gates but turned out to have no usable test data.

Run after ``lang_audit_build.py`` and after both corpus builders, then publish:

    python scripts/stage_audit_extras.py dist/lang_audit/<release>
    python scripts/publish_lang_audit.py dist/lang_audit/<release>

Idempotent: running it twice leaves the same release on disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import shortlist_pivots  # noqa: E402

# The pipeline, in run order, with what each step contributes. Ordered rather than
# alphabetical because the order is the instruction: each script consumes the previous
# one's output.
PIPELINE = [
    ("scripts/lang_audit_sources.py",
     "Snapshots every external catalogue into cache/lang_audit/ with a fetch timestamp."),
    ("scripts/lang_audit_overlap.py",
     "Counts shared Wikidata items between every pair of wikis from the FineWiki files."),
    ("scripts/lang_audit_coverage.py",
     "Greedy maximum set cover over those items: which partners reach a wiki's topics."),
    ("scripts/lang_audit_build.py",
     "Joins all of it into data/languages.parquet, languages.jsonl and shortlist.json."),
    ("scripts/shortlist_pivots.py",
     "Derives the shortlist from the row state and chooses each language's pivots."),
    ("scripts/build_eval_corpus.py",
     "Gathers the human-written test sets for the shortlist into the evaluation dataset."),
    ("scripts/build_baseline_corpus.py",
     "Downloads the existing OPUS and Tatoeba training data as the comparison baseline."),
    ("scripts/build_lexicon_corpus.py",
     "Gathers bilingual dictionaries, wordlists and token glosses into the lexicon dataset."),
    ("scripts/corpus_subsets.py",
     "Shared subset writer used by both corpus builders (<source>-<language> configs)."),
    ("scripts/stage_audit_extras.py",
     "Adds this script bundle and selected_languages.json to the staged audit release."),
    ("scripts/publish_lang_audit.py",
     "Validates the staged release, uploads it and waits for the Dataset Viewer."),
    ("scripts/publish_corpus.py",
     "The same for the evaluation and baseline datasets."),
    ("scripts/hf_publishing_auth.py",
     "Reads the write token from the macOS Keychain; no credential is ever written to disk."),
]

SUPPORTING = [
    ("configs/community_benchmarks.json",
     "Curated community test sets (PARME, xSID, NaLiBaSID) with pinned revisions."),
    ("tests/test_lang_audit.py",
     "Tests for the audit: code resolution, prefix collisions, thresholds, derived columns."),
    ("tests/test_eval_corpus.py",
     "Tests for the sentence corpora: parsing, pivots, de-duplication, contamination."),
    ("tests/test_lexicon_corpus.py",
     "Tests for the lexicon corpus and the licence tiering both corpora share."),
]

TEST_COMMAND = ".venv-publish/bin/python -m unittest discover -s tests -q"

# Where the companion datasets live, so the published list is navigable.
EVAL_DATASET = "sigiranic/underserved-translation-eval"
BASELINE_DATASET = "sigiranic/underserved-translation-baseline"
LEXICON_DATASET = "sigiranic/underserved-translation-lexicons"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latest(pattern: str) -> Path | None:
    """Most recent corpus release directory, or None if that corpus was never built."""
    candidates = sorted(
        p for p in (ROOT / "dist").glob(pattern) if (p / "manifest.json").exists()
    )
    return candidates[-1] if candidates else None


def _corpus_manifest(pattern: str) -> dict:
    release = latest(pattern)
    if release is None:
        return {}
    return json.loads((release / "manifest.json").read_text(encoding="utf-8"))


def selected_languages(release: Path) -> dict:
    """The selected languages with their pivots and the data each one ended up with."""
    rows = shortlist_pivots.load_rows(release)
    selection = shortlist_pivots.selection(release)
    evaluation = _corpus_manifest("eval_corpus/eval_*")
    baseline = _corpus_manifest("baseline_corpus/baseline_*")
    lexicon = _corpus_manifest("lexicon_corpus/lexicon_*")

    eval_langs = evaluation.get("languages", {})
    base_langs = baseline.get("languages", {})
    lex_langs = lexicon.get("languages", {})

    languages = []
    for config, entry in selection["languages"].items():
        row = rows[config]
        got = eval_langs.get(config, {})
        had = base_langs.get(config, {})
        words = lex_langs.get(config, {})
        languages.append({
            "finewiki_config": config,
            "iso639_3": entry["iso639_3"],
            "language_name": entry["language_name"],
            "family_name": row["family_name"],
            "opportunity_rank": entry["opportunity_rank"],
            "finewiki_articles": entry["finewiki_articles"],
            # Why it was selected: the four gates, stated per language rather than only
            # as a filter description, so a reader can see which margin is thin.
            "selection": {
                "has_commercial_mt": row["has_commercial_mt"],
                "evaluation_evidence": row["evaluation_evidence"],
                "meets_article_threshold": row["meets_article_threshold"],
                "training_sentences_public": row["training_sentences_public"],
                "training_data_saturated": row["training_data_saturated"],
            },
            "pivots": {code: info["reasons"] for code, info in entry["pivots"].items()},
            "evaluation": {
                "records": got.get("records", 0),
                "test": got.get("test", 0),
                "dev": got.get("dev", 0),
                "sources": got.get("sources", []),
                "by_source": got.get("by_source", {}),
            },
            "lexicon": {
                "entries": words.get("entries", 0),
                "redistributable_entries": words.get("redistributable_entries", 0),
                "sources": words.get("sources", []),
                "by_entry_type": words.get("by_entry_type", {}),
            },
            "baseline": {
                "records": had.get("records", 0),
                "human_records": had.get("human_records", 0),
                "human_share": had.get("human_share", 0.0),
                "corpora": had.get("corpora", []),
                "by_corpus_type": had.get("by_corpus_type", {}),
            },
        })

    without = sorted(evaluation.get("languages_without_any_test_data", []))
    return {
        "description": (
            "The languages this audit selected for low-resource translation work: a "
            "Wikipedia large enough to mine but not already saturated, at least one "
            "reachable human test set, and no Google or Microsoft Translator support. "
            "Ordered by opportunity_rank. Each entry also records the pivot languages "
            "chosen for it and how much evaluation and baseline data was actually found."
        ),
        "audit_release": release.name,
        "evaluation_release": evaluation.get("release_id"),
        "baseline_release": baseline.get("release_id"),
        "evaluation_dataset": EVAL_DATASET,
        "baseline_dataset": BASELINE_DATASET,
        "lexicon_dataset": LEXICON_DATASET,
        "lexicon_release": lexicon.get("release_id"),
        "count": len(languages),
        "with_evaluation_data": sum(1 for entry in languages if entry["evaluation"]["records"]),
        "without_any_test_data": without,
        "pivot_rule": shortlist_pivots.__doc__.strip().splitlines()[0],
        "languages": languages,
    }


def selected_languages_markdown(data: dict) -> str:
    """A readable version of the same list, for people who will not open the JSON."""
    lines = [
        "# Selected languages",
        "",
        data["description"],
        "",
        f"Audit release `{data['audit_release']}`; "
        f"{data['count']} languages, {data['with_evaluation_data']} of them with "
        "evaluation data.",
        "",
        "| # | config | ISO | language | family | articles | pivots | eval | lexicon | "
        "baseline | human baseline |",
        "|--:|---|---|---|---|--:|---|--:|--:|--:|--:|",
    ]
    for entry in data["languages"]:
        lines.append(
            f"| {entry['opportunity_rank']} | `{entry['finewiki_config']}` "
            f"| {entry['iso639_3'] or '—'} | {entry['language_name']} "
            f"| {entry['family_name'] or '—'} | {entry['finewiki_articles']:,} "
            f"| {', '.join(f'`{code}`' for code in entry['pivots'])} "
            f"| {entry['evaluation']['records']:,} "
            f"| {entry['lexicon']['entries']:,} "
            f"| {entry['baseline']['records']:,} "
            f"| {entry['baseline']['human_records']:,} |"
        )
    if data["without_any_test_data"]:
        names = ", ".join(f"`{code}`" for code in data["without_any_test_data"])
        lines += [
            "",
            f"{names} passed every gate on catalogue evidence but no human-written test "
            "set could be retrieved for them, so they carry no evaluation records. They "
            "are kept in the list because that absence is the finding, not an error.",
        ]
    lines += [
        "",
        "`eval`, `lexicon` and `baseline` are counts in "
        f"[{data['evaluation_dataset']}](https://huggingface.co/datasets/{data['evaluation_dataset']}) "
        f"and [{data['baseline_dataset']}](https://huggingface.co/datasets/{data['baseline_dataset']}). "
        "`human baseline` is the part of the baseline written by people rather than "
        "mined or extracted automatically -- the number a mined corpus has to beat.",
        "",
    ]
    return "\n".join(lines)


def rebuild_section(data: dict) -> str:
    """The README's Rebuilding section, listing the bundled code."""
    lines = [
        "## Rebuilding",
        "",
        "Every script in the pipeline is bundled under `scripts/`, with the curated",
        "benchmark config and the test suite. Run them in this order from a checkout that",
        "has `huggingface-hub` and `pyarrow` available:",
        "",
        "```bash",
    ]
    for path, _ in PIPELINE:
        if path.endswith(("hf_publishing_auth.py", "corpus_subsets.py")):
            continue  # imported by the others, not run directly
        lines.append(f"python {path}")
    lines += [
        "```",
        "",
        "| file | role |",
        "|---|---|",
    ]
    for path, role in PIPELINE + SUPPORTING:
        lines.append(f"| `{path}` | {role} |")
    lines += [
        "",
        f"The tests run with `{TEST_COMMAND}`.",
        "",
        "The first two steps do the network work and cache it; the rest are offline and",
        "cheap to re-run. Publishing needs a write token, which",
        "`scripts/hf_publishing_auth.py` reads from the system keyring -- no credential is",
        "stored in this repository.",
        "",
        "## Selected languages",
        "",
        f"`selected_languages.json` and `selected_languages.md` list the {data['count']} "
        "languages this audit selected, each with the pivot languages chosen for it and",
        "the amount of evaluation and baseline data that was actually found. The companion",
        f"datasets are [{data['evaluation_dataset']}]"
        f"(https://huggingface.co/datasets/{data['evaluation_dataset']}) (human test sets)",
        f"and [{data['baseline_dataset']}]"
        f"(https://huggingface.co/datasets/{data['baseline_dataset']}) (the existing",
        "training data to compare against).",
        "",
        "`shortlist.json` is the same selection with the full audit columns for each row;",
        "`selected_languages.json` adds the pivots and the outcome.",
        "",
    ]
    return "\n".join(lines)


def rewrite_card(release: Path, data: dict) -> None:
    """Replace the card's Rebuilding section, keeping the trailing schema line."""
    path = release / "README.md"
    text = path.read_text(encoding="utf-8")
    head, _, tail = text.partition("## Rebuilding")
    if not _:
        raise RuntimeError("dataset card has no '## Rebuilding' section to replace")
    # The schema/built line closes the card; keep it rather than re-deriving it here.
    trailing = [
        line for line in tail.splitlines() if line.startswith("Schema version")
    ]
    path.write_text(
        head.rstrip("\n") + "\n\n" + rebuild_section(data).rstrip("\n")
        + ("\n\n" + "\n".join(trailing) if trailing else "") + "\n",
        encoding="utf-8",
    )


def stage(release: Path) -> dict:
    """Copy the code in, write the selected-language list, update the manifest."""
    manifest_path = release / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    data = selected_languages(release)
    selected_json = release / "selected_languages.json"
    selected_json.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    selected_md = release / "selected_languages.md"
    selected_md.write_text(selected_languages_markdown(data), encoding="utf-8")

    copied = {}
    for path, role in PIPELINE + SUPPORTING:
        source = ROOT / path
        if not source.exists():
            raise FileNotFoundError(f"{path} is listed in the bundle but missing")
        target = release / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[path] = {"role": role, "sha256": _sha256(target)}

    manifest["rebuild"] = {
        "note": (
            "Every script needed to rebuild this release, copied verbatim from the "
            "project. Run the pipeline entries in the listed order."
        ),
        "test_command": TEST_COMMAND,
        "pipeline": [path for path, _ in PIPELINE],
        "files": copied,
    }
    manifest["selected_languages"] = {
        "count": data["count"],
        "with_evaluation_data": data["with_evaluation_data"],
        "without_any_test_data": data["without_any_test_data"],
        "configs": [entry["finewiki_config"] for entry in data["languages"]],
        "evaluation_dataset": EVAL_DATASET,
        "baseline_dataset": BASELINE_DATASET,
        "evaluation_release": data["evaluation_release"],
        "baseline_release": data["baseline_release"],
    }
    manifest["files"]["selected_languages.json"] = _sha256(selected_json)
    manifest["files"]["selected_languages.md"] = _sha256(selected_md)
    for path, record in copied.items():
        manifest["files"][path] = record["sha256"]

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    rewrite_card(release, data)

    return {
        "release": str(release),
        "scripts": len(copied),
        "languages": data["count"],
        "with_evaluation_data": data["with_evaluation_data"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "release", type=Path, nargs="?", default=None,
        help="staged audit release directory (default: the most recent)",
    )
    args = parser.parse_args(argv)
    release = args.release or shortlist_pivots.latest_release()
    report = stage(release)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
