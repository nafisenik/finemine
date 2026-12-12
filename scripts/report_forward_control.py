#!/usr/bin/env python3
"""Print the direction-control comparison: does it matter which side the model writes?

Reads the scored runs for the three arms ``build_forward_arms`` creates and lays them out so
the two matching rules sit side by side. Pair-matching and word-matching disagree here by
construction -- a pivot-language sentence is longer than one of ours -- so a single table that
showed only one of them would be choosing the comparison that flatters the expected answer.

Run inside the container, from the repo root:

    python3 scripts/report_forward_control.py
    python3 scripts/report_forward_control.py --metric chrf --model nllb600m
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

ARMS = ["forward", "ours_matched_forward", "ours_wordmatched_forward"]


def number(value, width: int = 7) -> str:
    """Right-aligned, or a dash when the metric is absent rather than zero."""
    if isinstance(value, (int, float)):
        return f"{value:{width}.2f}"
    return "-".rjust(width)


def arm_size(root: Path, pair: str, arm: str) -> tuple[int, int]:
    """Pairs and pivot-side words actually trained on, read back from the arm file."""
    path = root / "dist" / "data_value" / "arms" / pair / arm / "train.jsonl"
    if not path.exists():
        return 0, 0
    pairs = words = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            pairs += 1
            words += len((json.loads(line).get("pivot") or "").split())
    return pairs, words


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    # chrf2pp, not chrf_pp: the raw run writes sacrebleu's own name and only the export in
    # dist/results_export renames it. Reading the exported spelling here silently produced a
    # table of dashes that looked like six failed evaluations.
    parser.add_argument("--metric", default="chrf2pp")
    parser.add_argument("--model", default="nllb600m")
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()

    pattern = str(args.root / "dist" / "data_value" / "runs" / "*" / "*"
                  / args.model / "both" / "*" / "scores.json")
    scores: dict[tuple[str, str, str], dict] = {}
    for path in sorted(glob.glob(pattern)):
        parts = Path(path).parts
        pair, arm, way = parts[-6], parts[-5], parts[-2]
        if arm not in ARMS:
            continue
        scores[(pair, arm, way)] = json.loads(Path(path).read_text(encoding="utf-8"))

    pairs = sorted({key[0] for key in scores})
    if not pairs:
        print(f"no scored {args.model}/both runs for {', '.join(ARMS)}")
        return 1

    print(f"metric {args.metric}, model {args.model}\n")
    for pair in pairs:
        print(f"=== {pair}")
        print(f"{'arm':26} {'pairs':>7} {'words':>9} "
              f"{'to_pivot':>9} {'from_pivot':>11}")
        for arm in ARMS:
            count, words = arm_size(args.root, pair, arm)
            to_pivot = scores.get((pair, arm, "to_pivot"), {}).get(args.metric)
            from_pivot = scores.get((pair, arm, "from_pivot"), {}).get(args.metric)
            print(f"{arm:26} {count:7,} {words:9,} "
                  f"{number(to_pivot, 9)} {number(from_pivot, 11)}")
        # The two deltas that answer the question. from_pivot is the one to read first:
        # it is the direction that generates the low-resource language, so a model-written
        # low-resource side should cost most there.
        for rule, ours_arm in (("pair-matched", "ours_matched_forward"),
                               ("word-matched", "ours_wordmatched_forward")):
            line = [f"  {rule}: ours minus forward"]
            for way in ("to_pivot", "from_pivot"):
                ours = scores.get((pair, ours_arm, way), {}).get(args.metric)
                forward = scores.get((pair, "forward", way), {}).get(args.metric)
                if isinstance(ours, (int, float)) and isinstance(forward, (int, float)):
                    line.append(f"{way} {ours - forward:+.2f}")
                else:
                    line.append(f"{way} -")
            print("   ".join(line))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
