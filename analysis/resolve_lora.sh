cd /mnt/nikeghbal/gga
python3 scripts/best_recipe.py --work dist/data_value --explain --model llm_lora \
  --baseline-select-on chrf --reference glk-en/ours glk-en/human \
  --baseline-kv patience=5 --baseline-kv epochs=12 \
  --baseline-kv lora_learning_rate=3e-5 2>&1 | tail -16
