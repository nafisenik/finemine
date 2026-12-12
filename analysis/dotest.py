"""Does setting model.config.dropout after construction change anything?"""
import torch
from transformers import MarianConfig, MarianMTModel

cfg = MarianConfig(vocab_size=128, d_model=32, encoder_layers=1, decoder_layers=1,
                   encoder_attention_heads=2, decoder_attention_heads=2,
                   encoder_ffn_dim=32, decoder_ffn_dim=32, dropout=0.1,
                   activation_dropout=0.0, attention_dropout=0.0,
                   max_position_embeddings=32, decoder_start_token_id=2, pad_token_id=1)
m = MarianMTModel(cfg)
layer = m.model.encoder.layers[0]
print("before: config.dropout", m.config.dropout, "| layer.dropout", getattr(layer, "dropout", "n/a"))
for attr in ("dropout", "activation_dropout", "attention_dropout"):
    if hasattr(m.config, attr):
        setattr(m.config, attr, 0.3)
print("after : config.dropout", m.config.dropout, "| layer.dropout", getattr(layer, "dropout", "n/a"))
print("encoder module dropout attr:", getattr(m.model.encoder, "dropout", "n/a"))
print("self_attn.dropout:", getattr(layer.self_attn, "dropout", "n/a"))
print("nn.Dropout modules:", [type(x).__name__ for x in m.modules() if isinstance(x, torch.nn.Dropout)][:5])
