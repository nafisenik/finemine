#!/bin/bash
# Train and score the direction-control arms. One GPU, one stream.
#
#   bash scripts/run_forward_control.sh            # detached, logs to logs/forward_control.log
#   GPU=1 FOREGROUND=1 bash scripts/run_forward_control.sh   # in the foreground
#
# Three arms per pair, from build_forward_arms:
#
#   forward                   the model wrote the low-resource side
#   ours_matched_forward      ours at the same pair count  (gives forward ~1.4x the words)
#   ours_wordmatched_forward  ours at the same pivot-word count
#
# Both cuts are trained because they disagree, and reporting only one would be choosing the
# comparison that flatters the answer we expect. --direction both trains a single
# bidirectional model and scores it twice, which is what the from_pivot column needs:
# generating the low-resource language is where a model-written low-resource side should hurt
# most, and it is the direction Omnilingual MT calls the generation bottleneck.
#
# Device 1 is this project's card. GPU 0 stays free unless someone asks otherwise, per
# CONNECT.md and the standing instruction not to occupy both.
set -u
# Resolved before the cd, because the detached re-exec below runs this file again by path.
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")/.."

export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 384 cores on this node means ~384 OpenMP threads per torch process by default, which has
# exhausted the container's thread budget before and killed every run with "libgomp: Thread
# creation failed". These jobs are GPU-bound; eight is plenty. Same values as launch.sh.
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false

PY="${PY:-python3 scripts/data_value_experiment.py}"
MODEL="${MODEL:-nllb600m}"
PAIRS="${PAIRS:-glk-fa mzn-fa}"
ARMS="${ARMS:-forward ours_matched_forward ours_wordmatched_forward}"

run_one () {
  local lang="$1" pivot="$2" name="$3"
  local tag="$lang-$pivot/$name/$MODEL/both"
  local failed="dist/data_value/runs/$lang-$pivot/$name/$MODEL/both/failed.log"
  mkdir -p "$(dirname "$failed")"
  if [ ! -f "dist/data_value/arms/$lang-$pivot/$name/train.jsonl" ]; then
    echo "[skip] $tag -- arm not prepared"
    return 0
  fi
  echo "[start] $tag  $(date -u +%H:%M:%SZ)"
  # stderr to a file and echoed afterwards rather than teed: process substitution races the
  # read, and that is how sixteen runs of block 12 lost their failure reason.
  if ! $PY train --language "$lang" --pivot "$pivot" --arm "$name" \
                 --model "$MODEL" --direction both 2> "$failed"; then
    cat "$failed" >&2
    echo "[FAILED train] $tag -- $(grep -iE 'error|Error|raise|SystemExit' "$failed" \
          | tail -2 | tr '\n' ' ')"
    return 0
  fi
  local way
  for way in to_pivot from_pivot; do
    if ! $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" \
                      --model "$MODEL" --direction both \
                      --eval-direction "$way" 2> "$failed"; then
      cat "$failed" >&2
      echo "[FAILED eval] $tag $way -- $(grep -iE 'error|Error|raise|SystemExit' "$failed" \
            | tail -2 | tr '\n' ' ')"
    fi
  done
  rm -f "$failed"
  echo "[done]  $tag  $(date -u +%H:%M:%SZ)"
}

# Fail loudly rather than skipping quietly. The first attempt at this ran on the host instead
# of inside the poem container, found no torch, and reported six "[FAILED train]" lines in one
# second -- which is the better outcome only because `run_one` happens to echo the reason. The
# same mistake in hcc_arms.sh once printed SWEEP COMPLETE having trained nothing, so the
# environment is proved before the first run rather than assumed.
preflight () {
  python3 -c 'import torch, transformers' 2>/dev/null || {
    echo "FATAL: torch/transformers missing -- run this inside the poem container, not on"
    echo "       the host: podman exec poem bash -lc 'cd /mnt/nikeghbal/gga && bash scripts/run_forward_control.sh'"
    return 1; }
  python3 -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || {
    echo "FATAL: torch sees no CUDA device; CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
    return 1; }
  local visible
  visible=$(python3 -c 'import torch;print(torch.cuda.device_count())')
  [ "$visible" = "1" ] || {
    echo "FATAL: $visible GPUs visible; pin exactly one so the other card stays free"
    return 1; }
  [ -f dist/data_value/prepare_manifest.json ] || { echo "FATAL: no prepare manifest"; return 1; }
  local pair lang pivot name missing=0
  for pair in $PAIRS; do
    lang="${pair%%-*}"; pivot="${pair##*-}"
    for name in $ARMS; do
      [ -f "dist/data_value/arms/$lang-$pivot/$name/train.jsonl" ] || {
        echo "FATAL: arm not prepared: $lang-$pivot/$name"; missing=1; }
    done
  done
  [ "$missing" = "0" ] || return 1
  echo "preflight ok: torch $(python3 -c 'import torch;print(torch.__version__)'), "\
"1 GPU, $(python3 -c "
import json;print(len(json.load(open('dist/data_value/prepare_manifest.json'))['arms']))") arms in manifest"
}

main () {
  preflight || { echo "FORWARD CONTROL ABORTED $(date -u +%FT%TZ)"; exit 1; }
  echo "pinned to CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  local pair lang pivot name
  for pair in $PAIRS; do
    lang="${pair%%-*}"; pivot="${pair##*-}"
    for name in $ARMS; do
      run_one "$lang" "$pivot" "$name"
    done
  done
  echo "FORWARD CONTROL COMPLETE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

mkdir -p logs
# Re-exec this same file rather than passing the functions to `bash -c`: PY, MODEL, PAIRS and
# ARMS are shell variables, not exported, so a new shell would lose them and silently fall
# back to the defaults -- including for an operator who overrode ARMS on the command line.
if [ -z "${FOREGROUND:-}" ]; then
  FOREGROUND=1 exec setsid nohup bash "$SELF" > logs/forward_control.log 2>&1
fi
main
