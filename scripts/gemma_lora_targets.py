"""Pre-flight: do our LoRA target_modules exist on Gemma-4-12B, and what share do they carry?

Built on the meta device, so no weights are read and no GPU is touched -- this can run while
the Qwen column has the card. The question is worth asking before block 26 rather than during
it: data_value_experiment.train_causal_lora refuses any adapter covering less than 0.01% or
more than 5% of parameters, so a projection naming difference in gemma4_unified would kill all
eight sweep runs one after another, each after a 24 GB load.

    python scripts/gemma_lora_targets.py [--base google/gemma-4-12B-it] [--rank 16]
"""
from __future__ import annotations

import argparse
import collections


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="google/gemma-4-12B-it")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--targets", nargs="+",
                        default=["q_proj", "k_proj", "v_proj", "o_proj"])
    args = parser.parse_args()

    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig

    import data_value_experiment as dve

    config = AutoConfig.from_pretrained(args.base)
    loader = getattr(__import__("transformers"),
                     dve.CAUSAL_LOADERS[dve.MODELS["gemma_lora"]["loader"]])
    with init_empty_weights():
        model = loader.from_config(config)

    total = sum(p.numel() for p in model.parameters())
    hits: dict[str, list[int]] = collections.defaultdict(list)
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf in args.targets and hasattr(module, "weight"):
            hits[leaf].append(module.weight.numel())

    print(f"{args.base}: {total:,} parameters, {config.model_type}")
    missing = [t for t in args.targets if t not in hits]
    for target in args.targets:
        sizes = hits.get(target, [])
        print(f"  {target:8s} {len(sizes):4d} modules, "
              f"{sum(sizes):>14,} weights")
    if missing:
        print(f"MISSING: {missing} -- LoRA would attach to nothing or to too little. "
              "Inspect the names below and update target_modules.")
        leaves = collections.Counter(n.rsplit(".", 1)[-1] for n, _ in model.named_modules())
        print("  candidate leaf names:",
              ", ".join(f"{k}x{v}" for k, v in leaves.most_common(25)))
        return 1

    # Each targeted Linear gets two LoRA matrices: in_features x r and r x out_features.
    adapter = 0
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in args.targets and hasattr(module, "weight"):
            out_features, in_features = module.weight.shape
            adapter += args.rank * (in_features + out_features)
    share = adapter / (total + adapter)
    print(f"  rank {args.rank} adapter: {adapter:,} parameters, {share:.4%} of the model")
    verdict = "passes" if 0.0001 <= share <= 0.05 else "FAILS"
    print(f"  train_causal_lora's 0.01%-5% assertion: {verdict}")
    # Qwen3-4B reports 0.2924% at rank 16, which is the number to compare against.
    print(f"  (Qwen3-4B at rank 16 measured 0.2924%)")
    return 0 if 0.0001 <= share <= 0.05 else 1


if __name__ == "__main__":
    raise SystemExit(main())
