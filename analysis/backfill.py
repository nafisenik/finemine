"""Add dev chrF++ to LoRA runs that were trained before the LoRA path measured it.

The adapter is saved, so this is a generation pass, not a retrain: minutes instead of the
hour each of these runs cost. Written to `dev.best_eval_chrf2pp` with `dev_chrf_backfilled`
set, so a backfilled number is never mistaken for one produced during training.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "scripts")
from data_value_experiment import WORK, generate_causal_lora, load_jsonl

runs = [Path(p).resolve() for p in sys.argv[1:]]
if not runs:
    raise SystemExit("usage: backfill.py <run-dir> [...]")

for run in runs:
    record = run / "training_complete.json"
    config = json.loads(record.read_text())
    if (config.get("dev") or {}).get("best_eval_chrf2pp") is not None:
        print(f"{run}: already has dev chrF++"); continue
    # Older LoRA records do not carry language/pivot/arm, so fall back to the path:
    # runs/<language>-<pivot>/<arm>/<model>/<direction>/<variant...>
    parts = run.relative_to(WORK / "runs").parts
    pair, arm = parts[0], parts[1]
    language = config.get("language") or pair.split("-")[0]
    pivot = config.get("pivot") or pair.split("-")[1]
    arm = config.get("arm") or arm
    direction = config["direction"]
    folder = WORK / "arms" / f"{language}-{pivot}" / arm
    pairs = load_jsonl(folder / "dev.jsonl")
    sources = [r["low"] if direction == "to_pivot" else r["pivot"] for r in pairs]
    references = [r["pivot"] if direction == "to_pivot" else r["low"] for r in pairs]
    args = SimpleNamespace(language=language, pivot=pivot, generation_batch_size=24,
                           max_length=256)
    hypotheses = generate_causal_lora(args, str(run / "model"), sources, direction)
    import sacrebleu
    score = sacrebleu.CHRF(word_order=2).corpus_score(hypotheses, [references]).score
    config["dev"]["best_eval_chrf2pp"] = score
    config["dev_chrf_backfilled"] = True
    record.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print(f"{run}: dev chrF++ {score:.2f} over {len(hypotheses)} sentences", flush=True)
