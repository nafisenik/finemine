cd /local/home/nikeghbal/gga || exit 1
echo "=== dispatch order ==="
grep -E "^for block in" scripts/hcc_arms.sh
echo "=== block 16 remaining (frr pooled) ==="
for p in frr-en frr-de; do for a in ours_multipivot ours_multilingual; do
  f="dist/data_value/arms/$p/$a/train.jsonl"
  s="dist/data_value/runs/$p/$a/nllb600m/to_pivot/scores.json"
  [ -f "$f" ] && printf "%-8s %-20s prepared=%s scored=%s\n" "$p" "$a" yes "$([ -f "$s" ] && echo yes || echo NO)"
done; done
echo "=== block 20 run count (reference arms per language) ==="
total=0
for lang in glk bar mzn als frr; do
  n=0
  for pivot in en fa de; do for name in ours human lin_blind public_prose finetrans_clean; do
    [ -f "dist/data_value/arms/$lang-$pivot/$name/train.jsonl" ] && n=$((n+1))
  done; done
  echo "  $lang: $n"; total=$((total+n))
done
echo "  block 20 total: $total runs"
echo "=== block 15 run count (10 pairs x 8 arms x 2 directions, prepared only) ==="
b15=0
for pivotpair in "glk en" "glk fa" "bar en" "bar de" "mzn en" "mzn fa" "als en" "als de" "frr en" "frr de"; do
  set -- $pivotpair
  for name in ours human ours_matched_human lin_blind ours_matched_lin public_prose ours_plus_public finetrans_clean; do
    [ -f "dist/data_value/arms/$1-$2/$name/train.jsonl" ] && b15=$((b15+2))
  done
done
echo "  block 15 total: $b15 runs (both directions)"
echo "=== block 12 ==="
echo "  2 pairs x 4 arms x 3 models x 2 directions = 48 runs"
