#!/usr/bin/env python3
"""Fine-tune one private NLLB baseline for Persian↔Gilaki, with a GPU smoke test."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
import traceback

from nllb_translation import EncodedPairs, NllbCollator, encode_examples, extend_gilaki, set_languages
from translation_common import DIRECTIONS, load_jsonl, save_json, sha256_file


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-source", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    source = json.loads(args.model_source.read_text())
    preparation = json.loads((args.data_dir / "manifest.json").read_text())
    for name, expected in preparation["files"].items():
        if sha256_file(args.data_dir / name) != expected:
            raise ValueError("Prepared input hash changed: " + name)
    if preparation["parme_used_for_optimizer_or_checkpoint_selection"]:
        raise ValueError("Benchmark must not enter training or checkpoint selection")
    for name in ["HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "DO_NOT_TRACK"]:
        os.environ[name] = "1"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback, set_seed)

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Require exactly one explicitly pinned CUDA GPU")
    if config["bf16"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requested bf16 is not supported")
    torch.set_num_threads(4)
    set_seed(config["seed"])
    started = time.monotonic()
    metadata = {"started_at": utc_now(), "model_source": source, "config": config,
                "preparation": preparation, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
                "gpu": torch.cuda.get_device_name(0), "cuda_version": torch.version.cuda,
                "package_versions": {name: importlib.metadata.version(name) for name in
                                     ["torch", "transformers", "accelerate", "sacrebleu", "huggingface-hub"]}}
    save_json(args.run_dir / "training_manifest.json", metadata)
    tokenizer = AutoTokenizer.from_pretrained(source["snapshot_path"], use_fast=True,
                                             local_files_only=True, trust_remote_code=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(source["snapshot_path"], local_files_only=True,
                                                 trust_remote_code=False)
    extension = extend_gilaki(model, tokenizer)
    tokenizer_path = args.run_dir / "tokenizer_smoke"
    tokenizer.src_lang, tokenizer.tgt_lang = "pes_Arab", "glk_Arab"
    tokenizer.save_pretrained(tokenizer_path)
    reloaded = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)
    if reloaded.convert_tokens_to_ids("glk_Arab") != extension["glk_Arab_id"]:
        raise ValueError("Gilaki language tag did not survive tokenizer reload")
    encoded, diagnostics = {}, {"language_extension": extension}
    for split in ["train", "dev"]:
        examples = load_jsonl(args.data_dir / f"poetry_{split}.jsonl")
        encoded[split], diagnostics[split] = encode_examples(
            examples, tokenizer, max_length=config["max_sequence_length"], filter_overlength=split == "train")
        if not encoded[split]:
            raise ValueError("Empty encoded split: " + split)
        totals = diagnostics[split]
        unknown_rate = (totals["source_unknown_tokens"] + totals["target_unknown_tokens"]) / max(
            1, totals["source_tokens"] + totals["target_tokens"])
        if unknown_rate > .001:
            save_json(args.run_dir / "tokenizer_diagnostics.json", diagnostics)
            raise ValueError(f"Unexpected tokenizer UNK rate {unknown_rate:.3%}; inspect before training")
    save_json(args.run_dir / "tokenizer_diagnostics.json", diagnostics)
    model.config.use_cache = False
    model.generation_config.forced_bos_token_id = None
    model.to("cuda")
    collator = NllbCollator(tokenizer, model)
    selected = [next(value for value in encoded["train"] if value["example"]["direction"] == direction)
                for direction in DIRECTIONS]
    batch = {key: value.to("cuda") for key, value in collator([v["features"] for v in selected]).items()}
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["bf16"]):
        loss = model(**batch).loss
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite GPU smoke loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(norm):
        raise ValueError("Nonfinite GPU smoke gradients")
    optimizer.step()
    model.zero_grad(set_to_none=True)
    smoke = {"loss": float(loss.detach()), "gradient_norm": float(norm),
             "training_example_ids": [value["example"]["id"] for value in selected],
             "one_optimizer_update_on_training_data": True, "generation": {}}
    del optimizer, batch, loss
    torch.cuda.empty_cache()
    model.eval()
    for value in selected:
        example = value["example"]
        set_languages(tokenizer, example["direction"])
        inputs = tokenizer(example["source"], return_tensors="pt", truncation=False).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=config["bf16"]):
            generated = model.generate(**inputs, forced_bos_token_id=tokenizer.convert_tokens_to_ids(example["target_lang"]),
                                       max_new_tokens=48, num_beams=1, use_cache=True)
        smoke["generation"][example["direction"]] = tokenizer.decode(generated[0], skip_special_tokens=True)
    save_json(args.run_dir / "smoke_test.json", smoke)
    print(json.dumps({"event": "smoke_passed", **smoke}, ensure_ascii=False), flush=True)

    class BudgetAndLogCallback(TrainerCallback):
        def __init__(self):
            self.started = None
            self.stopped_for_budget = False

        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()

        def on_step_end(self, args, state, control, **kwargs):
            if time.monotonic() - self.started >= config["training_budget_seconds"]:
                self.stopped_for_budget = True
                control.should_training_stop = True
                control.should_evaluate = True
                control.should_save = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            print(json.dumps({"event": "training_log", "step": state.global_step,
                              "epoch": state.epoch, **(logs or {})}), flush=True)

    callback = BudgetAndLogCallback()
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.run_dir / "checkpoints"),
        num_train_epochs=config["num_train_epochs"], learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=config["per_device_eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        warmup_ratio=config["warmup_ratio"], weight_decay=config["weight_decay"],
        label_smoothing_factor=config["label_smoothing_factor"], bf16=config["bf16"], tf32=True,
        optim="adamw_torch", eval_strategy="steps", save_strategy="steps",
        eval_steps=config["eval_steps"], save_steps=config["eval_steps"],
        logging_steps=config["logging_steps"], save_total_limit=config["save_total_limit"],
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        predict_with_generate=False, group_by_length=True, dataloader_num_workers=0,
        report_to=[], push_to_hub=False, disable_tqdm=True, seed=config["seed"], data_seed=config["seed"],
    )
    trainer = Seq2SeqTrainer(model=model, args=training_args, processing_class=tokenizer,
                            data_collator=collator, train_dataset=EncodedPairs(encoded["train"]),
                            eval_dataset=EncodedPairs(encoded["dev"]), callbacks=[callback])
    outcome = trainer.train()
    final_dev = trainer.evaluate()
    trainer.model.config.use_cache = True
    model_path = args.run_dir / "model"
    trainer.save_model(str(model_path))
    tokenizer.src_lang, tokenizer.tgt_lang = "pes_Arab", "glk_Arab"
    tokenizer.save_pretrained(model_path)
    trainer.save_state()
    reloaded = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if reloaded.convert_tokens_to_ids("glk_Arab") != extension["glk_Arab_id"]:
        raise ValueError("Saved trained tokenizer lost Gilaki language token")
    result = {"finished_at": utc_now(), "wall_seconds_including_preparation": time.monotonic() - started,
              "training_seconds": time.monotonic() - callback.started,
              "stopped_for_budget": callback.stopped_for_budget, "epochs_completed": trainer.state.epoch,
              "global_steps": trainer.state.global_step, "best_checkpoint": trainer.state.best_model_checkpoint,
              "best_dev_loss": trainer.state.best_metric, "final_best_model_dev": final_dev,
              "train_metrics": outcome.metrics, "model_path": str(model_path),
              "maximum_allocated_gpu_bytes": torch.cuda.max_memory_allocated(),
              "maximum_reserved_gpu_bytes": torch.cuda.max_memory_reserved()}
    save_json(args.run_dir / "training_complete.json", result)
    print(json.dumps({"event": "training_complete", **result}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import sys
        if "--run-dir" in sys.argv:
            path = Path(sys.argv[sys.argv.index("--run-dir") + 1])
            save_json(path / "training_failed.json", {"at": utc_now(), "traceback": traceback.format_exc()})
        raise
