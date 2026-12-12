#!/usr/bin/env python3
"""Translate text with the saved bidirectional Persian/Gilaki checkpoint, offline."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

from nllb_translation import set_languages
from translation_common import DIRECTIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--direction", choices=DIRECTIONS, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--input-file", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    text = args.text if args.text is not None else args.input_file.read_text(encoding="utf-8")
    if not text.strip():
        parser.error("Source text is empty")
    for name in ["HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "DO_NOT_TRACK"]:
        os.environ[name] = "1"
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    torch.set_num_threads(4)
    if args.device == "cuda" and (torch.cuda.device_count() != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES")):
        parser.error("GPU inference requires exactly one explicitly pinned GPU; CPU is the default")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    fa, glk = [tokenizer.convert_tokens_to_ids(name) for name in ("pes_Arab", "glk_Arab")]
    if glk in (fa, tokenizer.unk_token_id):
        raise ValueError("Checkpoint has no real, distinct Gilaki language token")
    source_lang, target_lang = set_languages(tokenizer, args.direction)
    encoded = tokenizer(text, return_tensors="pt", truncation=False)
    if encoded["input_ids"].shape[-1] > 512:
        parser.error("Source exceeds 512 tokens; split it explicitly, not by silent truncation")
    unknown = int((encoded["input_ids"] == tokenizer.unk_token_id).sum())
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, local_files_only=True,
                                                 trust_remote_code=False).to(args.device).eval()
    use_bf16 = args.device == "cuda" and torch.cuda.is_bf16_supported()
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    with torch.inference_mode(), precision:
        generated = model.generate(**encoded.to(args.device),
                                   forced_bos_token_id=tokenizer.convert_tokens_to_ids(target_lang),
                                   num_beams=args.num_beams, max_new_tokens=args.max_new_tokens,
                                   do_sample=False, use_cache=True)
    tokens = generated[0].tolist()[1:]
    count = tokens.index(tokenizer.eos_token_id) + 1 if tokenizer.eos_token_id in tokens else len(tokens)
    limited = count >= args.max_new_tokens or tokenizer.eos_token_id not in tokens
    translation = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
    result = {"direction": args.direction, "source_lang": source_lang, "target_lang": target_lang,
              "translation": translation, "source_unknown_tokens": unknown, "length_limited": limited}
    if unknown or limited:
        print(f"Warning: source UNKs={unknown}; generation length-limited={limited}", file=sys.stderr)
    print(json.dumps(result, ensure_ascii=False) if args.json else translation)


if __name__ == "__main__":
    main()
