#!/usr/bin/env python3
"""Evaluate both directions on every official PARME test pair and held-out poetry."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import traceback

from nllb_translation import set_languages
from translation_common import (DIRECTIONS, directional_examples, load_jsonl, save_json, save_jsonl,
                                sha256_file)


def compute_metrics(hypotheses, references):
    if len(hypotheses) != len(references) or not references:
        raise ValueError("Every hypothesis needs a reference; empty sets are not scored")
    from sacrebleu.metrics import BLEU, CHRF
    metrics = {"bleu": BLEU(tokenize="13a"), "chrf": CHRF(), "chrf_plus_plus": CHRF(word_order=2)}
    return {name: {"score": float(metric.corpus_score(hypotheses, [references]).score),
                   "signature": str(metric.get_signature())} for name, metric in metrics.items()}


def repetitive(text):
    words = text.split()
    for size in range(1, 5):
        for index in range(max(0, len(words) - 4 * size + 1)):
            if all(words[index:index + size] == words[index + repeat * size:index + (repeat + 1) * size]
                   for repeat in range(1, 4)):
                return True
    return False


def generate_predictions(examples, model, tokenizer, config):
    import torch
    if len({example["direction"] for example in examples}) != 1:
        raise ValueError("Generation batches must have exactly one target-language direction")
    direction = examples[0]["direction"]
    _, target_lang = set_languages(tokenizer, direction)
    target_id = tokenizer.convert_tokens_to_ids(target_lang)
    if target_id == tokenizer.unk_token_id:
        raise ValueError("Target-language tag is UNK")
    predictions = [None] * len(examples)
    order = sorted(range(len(examples)), key=lambda index: len(examples[index]["source"].encode("utf-8")))
    batch_size = config["generation_batch_size"]
    for offset in range(0, len(order), batch_size):
        indices = order[offset:offset + batch_size]
        batch = [examples[index] for index in indices]
        encoded = tokenizer([example["source"] for example in batch], return_tensors="pt",
                            padding=True, truncation=False)
        source_lengths = encoded["attention_mask"].sum(dim=1).tolist()
        source_unk = (encoded["input_ids"] == tokenizer.unk_token_id).sum(dim=1).tolist()
        encoded = encoded.to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["bf16"]):
            generated = model.generate(**encoded, forced_bos_token_id=target_id,
                                       max_new_tokens=config["generation_max_new_tokens"],
                                       num_beams=config["generation_num_beams"], do_sample=False,
                                       use_cache=True)
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for local, index in enumerate(indices):
            tokens = generated[local].tolist()[1:]  # The decoder-start token itself can be EOS.
            eos = tokenizer.eos_token_id
            terminated = eos in tokens
            token_count = tokens.index(eos) + 1 if terminated else len(tokens)
            example = examples[index]
            prediction = texts[local].strip()
            predictions[index] = {"id": example["id"], "pair_id": example["pair_id"],
                                  "direction": direction, "source": example["source"],
                                  "reference": example["target"], "hypothesis": prediction,
                                  "source_tokens": source_lengths[local], "source_unk_tokens": source_unk[local],
                                  "generated_tokens": token_count,
                                  "length_limited": not terminated or token_count >= config["generation_max_new_tokens"],
                                  "empty": not bool(prediction), "repetitive": repetitive(prediction)}
        if offset % (batch_size * 10) == 0:
            print(json.dumps({"event": "generation_progress", "direction": direction,
                              "completed": min(offset + batch_size, len(order)), "total": len(order)}), flush=True)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    preparation = json.loads((args.data_dir / "manifest.json").read_text())
    for name, expected in preparation["files"].items():
        if sha256_file(args.data_dir / name) != expected:
            raise ValueError("Prepared evaluation input changed: " + name)
    if not (args.run_dir / "training_complete.json").exists():
        raise ValueError("No successfully completed training stage")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    if torch.cuda.device_count() != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Evaluation must stay on one explicitly pinned GPU")
    torch.set_num_threads(4)
    model_path = args.run_dir / "model"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tokenizer.convert_tokens_to_ids("glk_Arab") in (tokenizer.unk_token_id, tokenizer.convert_tokens_to_ids("pes_Arab")):
        raise ValueError("Saved model must distinguish Gilaki and Persian tags")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, local_files_only=True,
                                                 trust_remote_code=False).to("cuda").eval()
    pairs = load_jsonl(args.data_dir / "parme_test_pairs.jsonl")
    if len(pairs) != 1000:
        raise ValueError("Official PARME test must contain all 1000 pairs")
    datasets = {"parme_test": [example for pair in pairs for example in directional_examples(pair)],
                "poetry_test": load_jsonl(args.data_dir / "poetry_test.jsonl")}
    metadata = {pair["id"]: pair["metadata"] for pair in pairs}
    summary = {"started_at": datetime.now(timezone.utc).isoformat(), "model_path": str(model_path),
               "parme_revision": preparation["parme_revision"],
               "parme_test_varieties": preparation["parme_test_varieties"],
               "parme_test_orthographies": preparation["parme_test_orthographies"],
               "decoding": {key: config[key] for key in ["generation_num_beams", "generation_max_new_tokens",
                                                        "generation_batch_size", "bf16"]},
               "reference_normalization": "Original orthography; no custom spelling/diacritic normalization.",
               "evaluation_tasks": "Persian↔Gilaki, not the paper's Gilaki→English task.",
               "dialect_conditioning": "None; a generic glk_Arab tag, evaluated separately by reference variety.",
               "datasets": {}}
    started = time.monotonic()
    results = args.run_dir / "results"
    for dataset, examples in datasets.items():
        summary["datasets"][dataset] = {}
        for direction in DIRECTIONS:
            selected = [example for example in examples if example["direction"] == direction]
            predictions = generate_predictions(selected, model, tokenizer, config)
            if dataset == "parme_test":
                if len(predictions) != 1000:
                    raise ValueError("Missing PARME predictions")
                for prediction in predictions:
                    prediction["metadata"] = metadata[prediction["pair_id"]]
            save_jsonl(results / f"{dataset}_{direction}_predictions.jsonl", predictions)
            references = [prediction["reference"] for prediction in predictions]
            scores = {"examples": len(predictions),
                      "model": compute_metrics([p["hypothesis"] for p in predictions], references),
                      "copy_source_baseline": compute_metrics([p["source"] for p in predictions], references),
                      "empty_outputs": sum(p["empty"] for p in predictions),
                      "length_limited_outputs": sum(p["length_limited"] for p in predictions),
                      "repetitive_outputs": sum(p["repetitive"] for p in predictions),
                      "source_unk_tokens": sum(p["source_unk_tokens"] for p in predictions),
                      "source_truncations": 0}
            if dataset == "parme_test":
                variety_key = "variety (Western Gilaki|Eastern Gilaki)"
                by_variety = {}
                for variety in sorted({p["metadata"][variety_key] for p in predictions}):
                    subset = [p for p in predictions if p["metadata"][variety_key] == variety]
                    subset_refs = [p["reference"] for p in subset]
                    by_variety[variety] = {
                        "examples": len(subset),
                        "model": compute_metrics([p["hypothesis"] for p in subset], subset_refs),
                        "copy_source_baseline": compute_metrics([p["source"] for p in subset], subset_refs),
                    }
                if sum(value["examples"] for value in by_variety.values()) != 1000:
                    raise ValueError("Dialect breakdown lost test examples")
                scores["by_variety"] = by_variety
            summary["datasets"][dataset][direction] = scores
            save_json(results / "metrics.partial.json", summary)
            print(json.dumps({"event": "direction_scored", "dataset": dataset, "direction": direction,
                              **scores}), flush=True)
    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    summary["evaluation_wall_seconds"] = time.monotonic() - started
    summary["model_files_sha256"] = {path.name: sha256_file(path) for path in model_path.iterdir()
                                      if path.is_file() and path.suffix in [".json", ".safetensors", ".bin", ".model"]}
    save_json(results / "metrics.json", summary)
    save_json(args.run_dir / "evaluation_complete.json", {"results": str(results), "finished_at": summary["finished_at"]})
    print(json.dumps({"event": "evaluation_complete", "results": str(results)}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import sys
        if "--run-dir" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--run-dir") + 1])
            save_json(path / "evaluation_failed.json", {"traceback": traceback.format_exc()})
        raise
