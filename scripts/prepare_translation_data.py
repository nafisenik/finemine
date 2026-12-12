#!/usr/bin/env python3
"""Prepare family-isolated poetry splits and a frozen, external PARME test set."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import urllib.request

from translation_common import (check_direction_balance, directional_examples, exact_text_key,
                                lexical_key, read_jsonl, save_json, save_jsonl, sha256_file)

ROOT = Path(__file__).resolve().parents[1]
PARME_REVISION = "6df9269acc75377ed6be3bf2f7966c8e238a62bd"
VARIETY_COLUMN = "variety (Western Gilaki|Eastern Gilaki)"
SPECIFIC_SPAN_CHARS = 24


def parse_parme(text, expected_rows=None):
    reader = csv.DictReader(io.StringIO(text.lstrip("﻿")), delimiter="\t")
    required = {"fa_sentence", "translation"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("PARME requires named fa_sentence and translation columns")
    pairs = []
    for number, row in enumerate(reader, 1):
        surplus = row.pop(None, [])
        if any(value.strip() for value in surplus):
            raise ValueError(f"Unexpected nonempty TSV surplus at row {number}")
        if any(value is None for value in row.values()):
            raise ValueError(f"Missing TSV columns at row {number}")
        fa, glk = row["fa_sentence"], row["translation"]
        if not fa.strip() or not glk.strip():
            raise ValueError(f"Empty PARME language text at row {number}")
        pairs.append({"id": f"parme_glk_test_{number:04d}", "fa": fa, "glk": glk,
                      "metadata": {key: value for key, value in row.items()
                                   if key not in required}})
    if expected_rows is not None and len(pairs) != expected_rows:
        raise ValueError(f"PARME row count {len(pairs)} != expected {expected_rows}")
    return pairs


def validate_poetry(rows):
    ids = set()
    for row in rows:
        if row["id"] in ids:
            raise ValueError("Repeated poem ID")
        ids.add(row["id"])
        if row.get("sl") != "glk" or row.get("tl") != "fa":
            raise ValueError("Unexpected poem language direction")
        if not row.get("srcs") or len(row["srcs"]) != len(row.get("trgs", [])):
            raise ValueError("Empty or unequal poem spans")
        if any(not isinstance(value, str) or not value.strip() for value in row["srcs"] + row["trgs"]):
            raise ValueError("Empty/non-string poem text")


def poem_families(rows):
    """Conservative split grouping, not a new destructive corpus deduplication."""
    validate_poetry(rows)
    parents = list(range(len(rows)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parents[second] = first

    seen = {}
    for index, row in enumerate(rows):
        keys = [("message", mid) for mid in row.get("telegram_message_ids", [])]
        keys.extend((side, lexical_key("".join(row[side]))) for side in ("srcs", "trgs"))
        for glk, fa in zip(row["srcs"], row["trgs"]):
            a, b = lexical_key(glk), lexical_key(fa)
            if min(len(a), len(b)) >= SPECIFIC_SPAN_CHARS:
                keys.append(("specific_parallel_span", a, b))
        for key in keys:
            if key in seen:
                union(index, seen[key])
            else:
                seen[key] = index
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[find(index)].append(row)
    result = {}
    for members in groups.values():
        digest = hashlib.sha256("\n".join(sorted(row["id"] for row in members)).encode()).hexdigest()[:20]
        result["poem_family_" + digest] = sorted(members, key=lambda row: row["id"])
    return result


def split_families(families, benchmark, seed=42):
    blocked_fa = {lexical_key(pair["fa"]) for pair in benchmark}
    blocked_glk = {lexical_key(pair["glk"]) for pair in benchmark}
    excluded, available = [], []
    for family_id, poems in sorted(families.items()):
        hits = [{"poem_id": row["id"], "span_indices": pair["span_indices"], "kind": pair["kind"]}
                for row in poems for pair in poem_pairs(row, family_id, include_context=True)
                if lexical_key(pair["fa"]) in blocked_fa or lexical_key(pair["glk"]) in blocked_glk]
        if hits:
            excluded.append({"family_id": family_id, "poem_ids": [row["id"] for row in poems],
                             "reason": "Exact normalized PARME test-side match; entire family withheld.", "hits": hits})
        else:
            available.append(family_id)
    random.Random(seed).shuffle(available)
    weights = {key: sum(len(row["srcs"]) for row in families[key]) for key in available}
    total = sum(weights.values())
    remaining = {"train": total * .90, "dev": total * .05, "test": total * .05}
    assigned = {name: [] for name in remaining}
    # Fill the small held-out partitions first, then put the remainder in train.
    for key in available:
        if remaining["test"] > 0:
            split = "test"
        elif remaining["dev"] > 0:
            split = "dev"
        else:
            split = "train"
        assigned[split].append(key)
        remaining[split] -= weights[key]
    if len(available) >= 3 and any(not value for value in assigned.values()):
        raise ValueError("Family weighting produced an empty split")
    return assigned, excluded


def poem_pairs(row, family_id, include_context=False, context_bytes=512):
    for index, (glk, fa) in enumerate(zip(row["srcs"], row["trgs"]), 1):
        yield {"id": f"{row['id']}:span:{index}", "poem_id": row["id"], "family_id": family_id,
               "kind": "span", "span_indices": [index], "glk": glk, "fa": fa}
    if not include_context:
        return
    indices, glk_parts, fa_parts = [], [], []

    def context():
        return {"id": f"{row['id']}:context:{indices[0]}-{indices[-1]}", "poem_id": row["id"],
                "family_id": family_id, "kind": "context", "span_indices": list(indices),
                "glk": "\n".join(glk_parts), "fa": "\n".join(fa_parts)}

    for index, (glk, fa) in enumerate(zip(row["srcs"], row["trgs"]), 1):
        would_be = ("\n".join(glk_parts + [glk]), "\n".join(fa_parts + [fa]))
        if indices and max(len(value.encode("utf-8")) for value in would_be) > context_bytes:
            if len(indices) > 1:
                yield context()
            indices, glk_parts, fa_parts = [], [], []
        if max(len(glk.encode()), len(fa.encode())) > context_bytes:
            continue  # Its complete single span was already emitted; never truncate it.
        indices.append(index)
        glk_parts.append(glk)
        fa_parts.append(fa)
    if len(indices) > 1:
        yield context()


def prepare(rows, benchmark, seed=42):
    families = poem_families(rows)
    assigned, excluded = split_families(families, benchmark, seed)
    outputs, statistics = {}, {}
    normalized_pairs = {}
    for split, family_ids in assigned.items():
        examples, seen, duplicates = [], set(), 0
        normalized_pairs[split] = set()
        for family_id in family_ids:
            for row in families[family_id]:
                for pair in poem_pairs(row, family_id, include_context=split == "train"):
                    key = (exact_text_key(pair["glk"]), exact_text_key(pair["fa"]))
                    if key in seen:
                        duplicates += 1
                        continue
                    seen.add(key)
                    if pair["kind"] == "span":
                        a, b = lexical_key(pair["glk"]), lexical_key(pair["fa"])
                        if min(len(a), len(b)) >= SPECIFIC_SPAN_CHARS:
                            normalized_pairs[split].add((a, b))
                    examples.extend(directional_examples(pair))
        random.Random(seed).shuffle(examples)
        balance = check_direction_balance(examples)
        outputs[split] = examples
        statistics[split] = {"families": len(family_ids), "poems": sum(len(families[key]) for key in family_ids),
                             "directional_examples": len(examples), "directions": balance,
                             "kinds": dict(Counter(example["kind"] for example in examples)),
                             "exact_duplicate_pairs_removed_within_split": duplicates}
    for first, second in (("train", "dev"), ("train", "test"), ("dev", "test")):
        if set(assigned[first]) & set(assigned[second]) or normalized_pairs[first] & normalized_pairs[second]:
            raise ValueError("Specific poem-family/span leakage across splits")
    return outputs, assigned, excluded, {
        "seed": seed, "family_count": len(families),
        "largest_family_poems": max(map(len, families.values()), default=0),
        "specific_span_grouping_min_alphanumeric_characters": SPECIFIC_SPAN_CHARS,
        "split_counts": statistics, "excluded_benchmark_overlap_families": len(excluded),
        "excluded_benchmark_overlap_poems": sum(len(value["poem_ids"]) for value in excluded),
        "short_generic_phrases_may_overlap_poetry_splits": True,
        "parme_used_for_optimizer_or_checkpoint_selection": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/gilaki_fa_poems.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("Use a new output directory; do not overwrite an earlier experiment")
    raw = args.output_dir / "raw"
    raw.mkdir(parents=True)
    base = f"https://raw.githubusercontent.com/DOLMA-NLP/PARME/{PARME_REVISION}/"
    for remote, local in [("datasets/GLK-test.tsv", "GLK-test.tsv"), ("LICENSE", "PARME-LICENSE"),
                          ("readme.md", "PARME-readme.md")]:
        content = urllib.request.urlopen(base + remote, timeout=90).read()
        (raw / local).write_bytes(content)
    benchmark = parse_parme((raw / "GLK-test.tsv").read_text(encoding="utf-8-sig"), expected_rows=1000)
    rows = list(read_jsonl(args.corpus))
    outputs, assigned, excluded, statistics = prepare(rows, benchmark, args.seed)
    for split, examples in outputs.items():
        save_jsonl(args.output_dir / f"poetry_{split}.jsonl", examples)
    save_jsonl(args.output_dir / "parme_test_pairs.jsonl", benchmark)
    save_json(args.output_dir / "family_splits.json", assigned)
    save_jsonl(args.output_dir / "benchmark_overlap_exclusions.jsonl", excluded)
    statistics.update({"corpus_sha256": sha256_file(args.corpus), "corpus_poems": len(rows),
                       "corpus_aligned_spans": sum(len(row["srcs"]) for row in rows),
                       "parme_revision": PARME_REVISION, "parme_test_pairs": len(benchmark),
                       "parme_test_varieties": dict(Counter(pair["metadata"].get(VARIETY_COLUMN) for pair in benchmark)),
                       "parme_test_orthographies": dict(Counter(pair["metadata"].get("orthography") for pair in benchmark)),
                       "files": {path.name: sha256_file(path) for path in args.output_dir.glob("*.jsonl")},
                       "raw_files": {path.name: sha256_file(path) for path in raw.iterdir()}})
    save_json(args.output_dir / "manifest.json", statistics)
    print(json.dumps(statistics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
