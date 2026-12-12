#!/usr/bin/env python3
"""Reduce the Section 1 counts out of the corpora into one small JSON file.

The paper quotes counts over the baseline corpus and the language survey -- how many public
parallel records exist for the five languages, how many of them a person wrote, how many
pairs mining returns, how many articles each wiki holds. The corpora behind those counts are
4.7 GB and the paper never quotes their text, so the archive keeps this file instead and
`verify.py` checks the paper against it.

That makes this script the single point where the reduction happens, which is the thing to
distrust. Re-run it against the releases it names and the counts either reproduce or they
do not:

    python3 scripts/extract_intro_counts.py \
        --baseline dist/baseline_corpus/baseline_20261122T074107Z \
        --audit    dist/lang_audit/finewiki_audit_20261115T012342Z \
        --out      dist/paper_inputs/intro_counts.json

`--check` compares against an existing file instead of overwriting it, and exits non-zero on
any disagreement.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

# The five languages the paper works with, and the two provenance types counted as written
# by people. Both are stated in the output so a reader can reject the definition and recount.
FIVE = ["bar", "als", "frr", "glk", "mzn"]
HUMAN_TYPES = {"human_prose", "crowd_sentences"}

WHAT = ("The Section 1 counts, reduced out of the corpora so the paper's numbers can be "
        "checked without carrying 4.7 GB of corpus text. Every figure here is a count over "
        "the release named below; nothing is rounded or re-derived. Rebuild with "
        "scripts/extract_intro_counts.py.")


def reduce_counts(baseline: Path, audit: Path) -> dict:
    out = {
        "what": WHAT,
        "baseline_release": baseline.name,
        "audit_release": audit.name,
        "human_corpus_types": sorted(HUMAN_TYPES),
        "languages": {},
    }
    total = human = 0
    for code in FIVE:
        path = baseline / "languages" / f"{code}.jsonl"
        types: collections.Counter = collections.Counter()
        mined = count = 0
        with path.open() as handle:
            for line in handle:
                record = json.loads(line)
                count += 1
                types[record.get("corpus_type")] += 1
                # The only mined corpus available for four of the five languages.
                if (record.get("source") or "").endswith("wikimedia"):
                    mined += 1
        written = sum(n for kind, n in types.items() if kind in HUMAN_TYPES)
        total += count
        human += written
        out["languages"][code] = {
            "public_records": count,
            "human_written_records": written,
            "wikimedia_mined_pairs": mined,
            "records_by_corpus_type": dict(sorted(types.items(), key=lambda kv: -kv[1])),
        }
    out["five_language_public_records"] = total
    out["five_language_human_written_records"] = human
    out["five_language_human_share"] = round(human / total, 6)

    with (audit / "languages.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            code = row.get("wiki_prefix") or row.get("iso639_3")
            if code in out["languages"]:
                out["languages"][code].update({
                    "finewiki_articles": row.get("finewiki_articles"),
                    "wikipedia_articles_live": row.get("wikipedia_articles_live"),
                    "glottocode": row.get("glottocode"),
                    "family_id": row.get("family_id"),
                })
    missing = [c for c in FIVE if "finewiki_articles" not in out["languages"][c]]
    if missing:
        raise SystemExit(f"the audit release has no row for {', '.join(missing)}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="a baseline_corpus release directory")
    parser.add_argument("--audit", type=Path, required=True,
                        help="a lang_audit release directory")
    parser.add_argument("--out", type=Path,
                        default=Path("dist/paper_inputs/intro_counts.json"))
    parser.add_argument("--check", action="store_true",
                        help="compare against --out instead of writing it")
    args = parser.parse_args(argv)

    fresh = reduce_counts(args.baseline, args.audit)

    if args.check:
        if not args.out.is_file():
            print(f"{args.out} does not exist", file=sys.stderr)
            return 1
        stored = json.loads(args.out.read_text())
        # `what` is prose and may be reworded; everything else must match exactly.
        a = {k: v for k, v in fresh.items() if k != "what"}
        b = {k: v for k, v in stored.items() if k != "what"}
        if a == b:
            print(f"{args.out} matches the corpora")
            return 0
        for key in sorted(set(a) | set(b)):
            if a.get(key) != b.get(key):
                print(f"differs: {key}\n  stored: {b.get(key)}\n  fresh:  {a.get(key)}")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fresh, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: {fresh['five_language_public_records']} records, "
          f"{fresh['five_language_human_written_records']} written by people "
          f"({fresh['five_language_human_share'] * 100:.3f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
