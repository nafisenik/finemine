cd /local/home/nikeghbal/gga || exit 1
bash -n scripts/hcc_arms.sh && echo "server syntax OK"
refs="glk-en/ours glk-en/human glk-fa/ours glk-fa/human"
echo "=== with --baseline-select-on chrf (none measured yet: must fall back loudly) ==="
python3 scripts/best_recipe.py --work dist/data_value --explain \
  --baseline-select-on chrf --reference $refs 2>&1 | head -4
echo "=== block 20 would run ==="
grep -n "block 20\|block_20" scripts/hcc_arms.sh | head -3
