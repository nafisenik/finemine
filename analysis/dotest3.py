"""Does from_pretrained(dropout=...) reach the layers? Tiny synthetic checkpoint, no network."""
import tempfile
from transformers import MarianConfig, MarianMTModel, AutoModelForSeq2SeqLM

cfg = MarianConfig(vocab_size=128, d_model=32, encoder_layers=1, decoder_layers=1,
                   encoder_attention_heads=2, decoder_attention_heads=2,
                   encoder_ffn_dim=32, decoder_ffn_dim=32, dropout=0.1,
                   activation_dropout=0.0, attention_dropout=0.0,
                   max_position_embeddings=32, decoder_start_token_id=2, pad_token_id=1)
with tempfile.TemporaryDirectory() as d:
    MarianMTModel(cfg).save_pretrained(d)
    plain = AutoModelForSeq2SeqLM.from_pretrained(d)
    fixed = AutoModelForSeq2SeqLM.from_pretrained(d, dropout=0.3, activation_dropout=0.3,
                                                  attention_dropout=0.3)
    for name, m in (("stock", plain), ("dropout=0.3", fixed)):
        layer = m.base_model.encoder.layers[0]
        print(f"{name:12s} config={m.config.dropout} layer={layer.dropout} "
              f"attn={layer.self_attn.dropout} act={layer.activation_dropout}")
