cd /local/home/nikeghbal/gga || exit 1
b15=0
for pp in "glk en" "glk fa" "bar en" "mzn en" "mzn fa"; do
  set -- $pp
  for name in ours human ours_matched_human lin_blind ours_matched_lin \
              public_prose ours_plus_public finetrans_clean; do
    [ -f "dist/data_value/arms/$1-$2/$name/train.jsonl" ] && b15=$((b15+2))
  done
done
echo "block 15 narrowed: $b15 runs (both directions)"
