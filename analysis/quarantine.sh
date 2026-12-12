cd /mnt/nikeghbal/gga
Q=dist/data_value/invalid_dropout
mkdir -p "$Q"
cat > "$Q/README.txt" <<'NOTE'
Runs filed under a --dropout recipe that was never applied.

data_value_experiment.py set model.config.dropout AFTER from_pretrained. Marian and M2M100
copy config.dropout into a float on every layer at construction time and then call
F.dropout(p=self.dropout); there is no nn.Dropout module to reconfigure, and no layer ever saw
0.3. Verified: constructing a MarianMTModel at dropout=0.1 and then setting config.dropout=0.3
leaves layer.dropout at 0.1. Fixed by passing dropout as a from_pretrained kwarg, which does
reach the layers (layer=0.3, attn=0.3, act=0.3), plus an assertion that refuses to train when
it does not.

These runs are therefore NOT measurements of dropout. They are, usefully, repeat runs of the
recipe without dropout, so the gap between each pair is this setup's run-to-run noise:
  glk-en/ours   lr3e-4  19.7883 vs 19.8091  ->  0.021 chrF++
  glk-en/human  lr3e-4  17.0684 vs 17.0686  ->  0.0001 chrF++
Moved out of runs/ so the dev-recipe selector and the results table cannot cite them.
NOTE
moved=0
for arm in ours human; do
  for d in dist/data_value/runs/glk-en/$arm/marian/to_pivot/do0.3; do
    [ -d "$d" ] || continue
    mkdir -p "$Q/glk-en/$arm/marian/to_pivot"
    mv "$d" "$Q/glk-en/$arm/marian/to_pivot/do0.3" && moved=$((moved+1))
  done
done
echo "quarantined $moved dropout path(s)"
find "$Q" -name scores.json | wc -l
find dist/data_value/runs -path '*marian*do0.3*' -name scores.json | wc -l
