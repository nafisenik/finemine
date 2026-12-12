# The one gap in the five-language table: glk-fa had no untrained baseline, so its gain over
# off-the-shelf NLLB could not be quoted. Decode-only -- the zeroshot "model" trains nothing.
cd /mnt/nikeghbal/gga
export HF_HOME=/mnt/nikeghbal/hf CUDA_VISIBLE_DEVICES=1
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="python3 scripts/data_value_experiment.py"
for d in to_pivot from_pivot; do
  echo "=== glk-fa zeroshot $d"
  $PY train    --language glk --pivot fa --arm ours --model zeroshot --direction "$d" \
    || echo "[FAILED train] $d"
  $PY evaluate --language glk --pivot fa --arm ours --model zeroshot --direction "$d" \
    || echo "[FAILED eval] $d"
done
echo "ZEROSHOT GLK-FA DONE"
