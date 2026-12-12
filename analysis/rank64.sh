#!/bin/bash
# Re-probe the LoRA rank knob at the rate that actually won, not at the stock 2e-4.
#
# The first rank-64 probe ran at the library default because Qwen's rate had not resolved:
# its comparison point (3e-5) was missing dev chrF++ on the PARME arm, so the selector saw
# one shared arm, fell below --min-arms 2, and stage 2 fell back to the baseline. The
# backfill fixed the comparison point; this measures rank at 5e-4, where it belongs.
set -u
cd /mnt/nikeghbal/gga
export CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="python3 scripts/data_value_experiment.py"
RECIPE="--select-on chrf --patience 5 --epochs 12 --lora-learning-rate 5e-4 --lora-rank 64"
for arm in ours human; do
  echo "=== $(date -u +%H:%M:%S) glk-en/$arm/llm_lora/to_pivot rank64@5e-4"
  $PY train --language glk --pivot en --arm "$arm" \
      --model llm_lora --direction to_pivot $RECIPE || { echo "train failed: $arm"; continue; }
  $PY evaluate --language glk --pivot en --arm "$arm" \
      --model llm_lora --direction to_pivot $RECIPE || echo "evaluate failed: $arm"
done
echo "=== $(date -u +%H:%M:%S) rank64 probe done"
