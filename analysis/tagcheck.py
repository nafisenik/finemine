from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
vocab = t.get_vocab()
for tag in ("als_Latn", "gsw_Latn", "bar_Latn", "frr_Latn", "glk_Arab", "mzn_Arab",
            "deu_Latn", "pes_Arab", "ltz_Latn", "lim_Latn"):
    print("  %-10s %s" % (tag, "IN NLLB" if tag in vocab else "absent"))
