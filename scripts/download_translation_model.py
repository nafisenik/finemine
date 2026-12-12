#!/usr/bin/env python3
"""Resolve a public model revision and download only its PyTorch inference assets."""
import argparse
from pathlib import Path

from translation_common import save_json


def main():
    from huggingface_hub import HfApi, snapshot_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--revision", help="Pin the recorded model revision when reproducing a run")
    args = parser.parse_args()
    info = HfApi(token=False).model_info(args.model, revision=args.revision)
    filenames = [entry.rfilename for entry in info.siblings]
    safe = any(filename.endswith(".safetensors") for filename in filenames)
    weights = "*.safetensors" if safe else "pytorch_model*.bin"
    snapshot = snapshot_download(args.model, revision=info.sha, token=False,
                                 allow_patterns=["*.json", "*.model", weights, "README.md", "LICENSE*"],
                                 max_workers=2)
    metadata = {"model_name": args.model, "revision": info.sha, "snapshot_path": snapshot,
                "weight_format": "safetensors" if safe else "pytorch",
                "license": info.card_data.to_dict().get("license") if info.card_data else None}
    save_json(args.output, metadata)
    print(metadata, flush=True)


if __name__ == "__main__":
    main()
