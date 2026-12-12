"""Can this container load Gemma 4 12B at all, and under which class?"""
import transformers
print("transformers", transformers.__version__)
for name in ("AutoModelForMultimodalLM", "AutoModelForCausalLM", "AutoModelForImageTextToText",
             "AutoProcessor"):
    print(f"  {name:32s} {'yes' if hasattr(transformers, name) else 'MISSING'}")
try:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained("google/gemma-4-12B-it")
    print("config model_type:", getattr(cfg, "model_type", "?"))
    print("architectures:", getattr(cfg, "architectures", None))
    text = getattr(cfg, "text_config", None)
    if text is not None:
        print("text_config:", getattr(text, "model_type", "?"),
              "layers", getattr(text, "num_hidden_layers", "?"),
              "hidden", getattr(text, "hidden_size", "?"))
except Exception as error:
    print("config load failed:", type(error).__name__, error)
