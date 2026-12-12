"""Verify the fix on the real checkpoints: does the kwarg reach the layers?"""
import sys
sys.path.insert(0, "scripts")
import torch
from transformers import AutoModelForSeq2SeqLM
from data_value_experiment import marian_base

for name, base in (("marian", marian_base("glk", "en", "to_pivot")),
                   ("nllb600m", "facebook/nllb-200-distilled-600M")):
    if not base:
        print(name, "-> no checkpoint"); continue
    m = AutoModelForSeq2SeqLM.from_pretrained(base, dtype=torch.bfloat16, dropout=0.3,
                                              activation_dropout=0.3, attention_dropout=0.3)
    layer = m.base_model.encoder.layers[0]
    print(f"{name:9s} {base:34s} config={m.config.dropout} layer={layer.dropout} "
          f"attn={layer.self_attn.dropout} act={layer.activation_dropout}")
    del m
