#!/usr/bin/env python3
"""CPU regression check: mixed-language labels, decoder shifting and Trainer smoothing."""
import argparse
import json
import math
from pathlib import Path
import tempfile

from nllb_translation import EncodedPairs, NllbCollator
from translation_common import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from transformers import (AutoTokenizer, M2M100Config, M2M100ForConditionalGeneration,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)
    torch.set_num_threads(2)
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True, trust_remote_code=False)
    fa, glk = [tokenizer.convert_tokens_to_ids(name) for name in ("pes_Arab", "glk_Arab")]
    if glk in (fa, tokenizer.unk_token_id):
        raise ValueError("Test tokenizer has no distinct Gilaki tag")
    model = M2M100ForConditionalGeneration(M2M100Config(
        vocab_size=max(len(tokenizer), 256206), d_model=8, encoder_layers=1, decoder_layers=1,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16,
        pad_token_id=tokenizer.pad_token_id, bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id, decoder_start_token_id=tokenizer.eos_token_id, use_cache=False))
    entries = [{"features": {"input_ids": [fa, 10, 2], "attention_mask": [1, 1, 1], "labels": [glk, 11, 12, 2]}},
               {"features": {"input_ids": [glk, 13, 2], "attention_mask": [1, 1, 1], "labels": [fa, 14, 2]}}]
    collator = NllbCollator(tokenizer, model)
    batch = collator([entry["features"] for entry in entries])
    assert torch.all(batch["decoder_input_ids"][:, 0] == tokenizer.eos_token_id)
    assert batch["decoder_input_ids"][:, 1].tolist() == [glk, fa]
    assert not torch.any(batch["decoder_input_ids"] == -100)
    assert torch.any(batch["labels"] == -100)
    with tempfile.TemporaryDirectory(prefix="trainer_regression_") as temporary:
        trainer = Seq2SeqTrainer(
            model=model, processing_class=tokenizer, data_collator=collator,
            train_dataset=EncodedPairs(entries),
            args=Seq2SeqTrainingArguments(output_dir=temporary, use_cpu=True, max_steps=1,
                                          per_device_train_batch_size=2, label_smoothing_factor=.1,
                                          save_strategy="no", report_to=[], disable_tqdm=True,
                                          dataloader_pin_memory=False))
        outcome = trainer.train()
        assert trainer.state.global_step == 1 and math.isfinite(outcome.training_loss)
    result = {"passed": True, "device": "cpu", "model": "tiny random M2M100, not the translation model",
              "trainer_steps": 1, "label_smoothing_factor": .1,
              "decoder_start_and_mixed_target_prefixes_verified": True,
              "padding_ignored_and_decoder_minus100_replaced": True}
    save_json(args.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
