#!/usr/bin/env python3
"""Pick the fine-tuning recipe that won on DEV, and print it as flags.

Used by the sweep to parameterise the best-policy pass, so the recipe is chosen from the
measurements rather than from a guess baked in at launch time.

The important constraint is which numbers this is allowed to read. It reads
`training_complete.json` -> `dev`, written during training, and it never opens
`scores.json`. Choosing a recipe by test chrF++ and then reporting test chrF++ is selection
on the test set: it inflates the headline number by exactly the amount of the search, and
it is invisible in the results table. So the test set is not reachable from here, by
construction rather than by discipline.

A recipe has to win on more than one arm to be adopted. A single arm's dev curve on a few
thousand sentences moves by more than the effect being measured, and adopting a recipe that
won once would be fitting the recipe to noise.

    python3 scripts/best_recipe.py --work dist/data_value \\
        --reference glk-en/ours bar-en/ours
    # -> --select-on chrf --patience 5 --epochs 12
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

# The flags that reproduce each recorded recipe. Keyed by the fields as training wrote them,
# so a recipe that cannot be reproduced as a command line cannot be selected either.
FLAG_FOR = {
    "select_on": lambda v: ["--select-on", str(v)],
    "patience": lambda v: ["--patience", str(int(v))],
    "epochs": lambda v: ["--epochs", str(v)],
    "label_smoothing": lambda v: ["--label-smoothing", str(v)],
    "dropout": lambda v: ["--dropout", str(v)],
    "learning_rate": lambda v: ["--learning-rate", f"{v:g}"],
    "warmup_steps": lambda v: ["--warmup-steps", str(int(v))],
    "max_steps": lambda v: ["--max-steps", str(int(v))],
    "lora_learning_rate": lambda v: ["--lora-learning-rate", f"{v:g}"],
    "lora_rank": lambda v: ["--lora-rank", str(int(v))],
}
# Every field that changes what training does has to appear here, or two runs that differ
# only in that field hash to the same recipe and the later one silently overwrites the
# earlier one's dev score. That is not hypothetical: learning_rate was missing, so block
# 18's lr1e-4 runs collided with block 8's lr3e-5 runs under the key
# `sel-chrf/pat5/ep12`, and which dev number survived depended on path sort order.
BASELINE = {"select_on": "loss", "patience": 0, "epochs": 3,
            "label_smoothing": 0.0, "dropout": None,
            "learning_rate": 3e-5, "warmup_steps": 0, "max_steps": 0,
            # The LoRA path ignores learning_rate and uses this instead; both appear here so
            # a seq2seq sweep and an adapter sweep cannot hash to the same recipe.
            "lora_learning_rate": 2e-4, "lora_rank": 16}


def recipe_of(config: dict) -> tuple:
    return tuple(sorted((name, config.get(name, default))
                        for name, default in BASELINE.items()))


def flags_for(recipe: tuple) -> list[str]:
    # The LoRA path records its rate under both names -- `learning_rate` because that is what
    # it used, `lora_learning_rate` because that is the flag that sets it -- so an adapter
    # recipe would otherwise come back as "--learning-rate 5e-4 --lora-learning-rate 5e-4".
    # Harmless for the adapter arm, which ignores --learning-rate, but the string is then not
    # portable: handed to a seq2seq arm it would silently set a rate nobody chose.
    settings = dict(recipe)
    adapter = settings.get("lora_learning_rate") != BASELINE["lora_learning_rate"]
    flags = []
    for name, value in recipe:
        if value == BASELINE[name] or value is None:
            continue
        if adapter and name == "learning_rate":
            continue
        flags += FLAG_FOR[name](value)
    return flags


def dev_signals(config: dict) -> dict[str, float]:
    """Every dev number this run can be ranked by, keyed by signal. Higher is better.

    A run reports its eval loss always and its dev chrF++ only under `--select-on chrf`,
    which is the only mode that generates on dev. Reporting just the preferred one made the
    selector unable to adopt anything: the baseline selects on loss, so it has no dev
    chrF++, and every candidate recipe built on `--select-on chrf` had no loss to offer
    back -- the two shared no signal and the comparison was always empty. Returning both
    lets `collect` fall back to the signal the baseline actually provides.
    """
    dev = config.get("dev") or {}
    signals: dict[str, float] = {}
    if dev.get("best_eval_loss") is not None:
        # Keyed by smoothing level, and negated so higher is better. Smoothed and
        # unsmoothed loss are different scales: smoothing 0.1 moved this setup's training
        # loss from 7.81 to 18.47, because smoothed cross-entropy over a 256k vocabulary
        # has a large floor. Ranking them together would measure the constant, not the
        # recipe.
        label = config.get("label_smoothing", 0.0)
        signals[f"loss@ls{label}"] = -float(dev["best_eval_loss"])
    if dev.get("best_eval_chrf2pp") is not None:
        signals["chrf2pp"] = float(dev["best_eval_chrf2pp"])
    return signals


def collect(work: Path, references: list[str], model: str | None = None) -> dict:
    """Group every reference arm's runs by recipe, keeping the dev signal separate.

    `model` restricts the search to one model's runs. The ladder needs that: a rate that
    suits a 600M seq2seq has no reason to suit a 4B LoRA adapter, and pooling their dev
    curves would pick a compromise that is right for neither.
    """
    by_recipe: dict[tuple, dict[str, dict[str, float]]] = defaultdict(
        lambda: defaultdict(dict))
    for path in sorted((work / "runs").rglob("training_complete.json")):
        relative = path.relative_to(work / "runs").parts
        arm_key = f"{relative[0]}/{relative[1]}"
        if arm_key not in references:
            continue
        # runs/<language-pivot>/<arm>/<model>/<direction>/<variant...>/
        if model and (len(relative) < 3 or relative[2] != model):
            continue
        config = load(path)
        # Keyed by signal as well as recipe, so numbers on different scales are never
        # ranked against each other. `main` then picks one signal for the whole comparison.
        for signal, value in dev_signals(config).items():
            by_recipe[recipe_of(config)][signal][arm_key] = value
    return by_recipe


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=Path("dist/data_value"))
    parser.add_argument("--reference", nargs="+",
                        default=["glk-en/ours", "bar-en/ours"],
                        help="the arms a recipe has to win on to be adopted")
    parser.add_argument("--min-arms", type=int, default=2,
                        help="how many reference arms a recipe must beat the baseline on")
    parser.add_argument("--model",
                        help="only read this model's runs; required when choosing a recipe "
                             "for anything other than the default model, since dev curves "
                             "from different architectures are not comparable")
    parser.add_argument("--baseline-select-on", default="loss", choices=("loss", "chrf"),
                        help="which baseline run is the comparison point; 'chrf' uses the "
                             "defaults-but-generating-on-dev run, so candidates can be "
                             "ranked on dev chrF++ instead of dev loss")
    parser.add_argument("--baseline-kv", action="append", default=[], metavar="NAME=VALUE",
                        help="override one field of the comparison point, repeatable. The "
                             "ladder needs this: its models have no run at the program "
                             "defaults, so their comparison point is the stock *rate* on "
                             "top of the chosen epoch recipe, not the stock everything.")
    parser.add_argument("--explain", action="store_true",
                        help="print the ranking to stderr as well as the winning flags")
    args = parser.parse_args()

    # The comparison point, as a recipe. --baseline-kv lets the caller name a run other
    # than the program defaults, which is what the ladder requires: a marian or LoRA arm has
    # no run at 3 epochs / loss selection, so comparing its rate sweep against "the
    # defaults" found no reference at all and answered "nothing beat the baseline" while
    # test chrF++ was climbing 14.98 -> 19.81 across the sweep. Its real comparison point is
    # the stock rate at the same epoch recipe, which the sweep already contains. Parsed here,
    # before anything is read, so a typo fails loudly instead of quietly reverting to the
    # defaults -- the exact failure this option exists to remove.
    overrides: dict = {} if args.baseline_select_on == "loss" else {"select_on": "chrf"}
    for item in args.baseline_kv:
        name, _, value = item.partition("=")
        if name not in BASELINE:
            raise SystemExit(f"--baseline-kv {name}: not a recipe field")
        current = BASELINE[name]
        if isinstance(current, bool) or current is None or isinstance(current, str):
            overrides[name] = value
        elif isinstance(current, int) and not isinstance(current, float):
            overrides[name] = int(float(value))
        else:
            overrides[name] = float(value)

    by_recipe = collect(args.work, args.reference, args.model)
    if not by_recipe:
        return 0                      # nothing measured yet: the caller keeps its default

    # Which run is the comparison point. The default-everything run selects on loss and so
    # never generates on dev, which forces the whole ranking onto dev loss -- and loss is
    # the wrong currency for judging recipes built on `--select-on chrf`, whose entire
    # purpose is to stop optimising it. Measured: the 12-epoch recipe read -0.015 dev loss
    # on bar-en/lin_blind while that arm's test chrF++ rose 38.95 -> 38.98. A baseline run
    # that differs from the defaults only by generating on dev (same rate, same 3 epochs,
    # patience 0, so the same training trajectory) restores chrF++ as the signal.
    baseline_key = recipe_of(overrides)
    if baseline_key not in by_recipe:
        # Not measured yet. Fall back rather than silently answering "keep the baseline",
        # which would look identical to "nothing won".
        if args.explain:
            import sys
            print(f"comparison point {overrides or 'defaults'} has no runs; "
                  f"falling back to the default baseline", file=sys.stderr)
        baseline_key = recipe_of({})
        if baseline_key not in by_recipe:
            return 0

    # One signal for the whole ranking. Margins from different signals are not comparable
    # -- a 0.5 gain in negated loss and a 1.5 gain in chrF++ cannot be ordered -- so the
    # choice is made once: dev chrF++ when the baseline generated on dev, otherwise the
    # baseline's loss, which every run reports.
    available = by_recipe[baseline_key]
    signal = ("chrf2pp" if "chrf2pp" in available
              else next(iter(sorted(available)), None))
    if signal is None:
        return 0                          # the baseline has no dev number to compare to

    best, best_wins, best_margin = None, 0, 0.0
    report = []
    reference = available[signal]
    for recipe, signals in by_recipe.items():
        if recipe == baseline_key:
            continue
        scores = signals.get(signal)
        if not scores:
            continue
        shared = sorted(set(scores) & set(reference))
        if not shared:
            continue
        deltas = {arm: scores[arm] - reference[arm] for arm in shared}
        wins = sum(1 for value in deltas.values() if value > 0)
        margin = sum(deltas.values()) / len(deltas)
        report.append((wins, margin, recipe, deltas))
        if wins >= args.min_arms and (wins, margin) > (best_wins, best_margin):
            best, best_wins, best_margin = recipe, wins, margin

    if args.explain:
        import sys
        for wins, margin, recipe, deltas in sorted(report, reverse=True):
            print(f"{wins}/{len(deltas)} arms, mean dev {signal} {margin:+.3f}: "
                  f"{' '.join(flags_for(recipe)) or 'baseline'}", file=sys.stderr)
            for arm, delta in sorted(deltas.items()):
                print(f"    {arm:24s} {delta:+.3f}", file=sys.stderr)
        if best is None:
            print(f"no recipe beat the baseline on {args.min_arms}+ reference arms; "
                  f"keeping the baseline", file=sys.stderr)

    # Empty output means "keep the baseline", which is the right answer when nothing won.
    print(" ".join(flags_for(best)) if best else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
