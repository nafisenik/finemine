#!/bin/bash
# Score the adapter runs that were trained into a sel-chrf path and then evaluated against
# the path without it, so their 67 minutes of training is not thrown away.
#
#   podman exec -d poem bash -lc 'cd /mnt/nikeghbal/gga && setsid nohup \
#       bash scripts/recover_orphans.sh > /dev/null 2>&1 < /dev/null &'
#   DRY=1 bash scripts/recover_orphans.sh     # list what it would do, touch nothing
#
# How they came about: --select-on chrf is not available on the adapter path, so main() now
# folds it to loss before run_label builds the run directory. Train and evaluate are separate
# processes, and that change landed between them for whatever was in flight -- those runs
# wrote .../to_pivot/sel-chrf/pat5/ep12/loralr<rate>/ms3000 and were then looked for one
# segment shallower. The adapter is intact; only the scoring pass was lost.
#
# It discovers them rather than taking a list, because a hand-written list is exactly as
# complete as the person who wrote it, and two were visible in the logs only because they had
# failed within the retention window.
#
# Idempotent, because scripts/hcc.sh retries the whole remote command when ssh returns
# non-zero: a run already moved is skipped, and evaluate exits early on its own scores.json.
set -u
cd "$(dirname "$0")/.."

# Everything launch.sh exports, because this script runs the evaluate stage directly instead
# of going through it. Without the pin, torch takes device 0 -- which is the GPU reserved for
# the rest of the group and must stay free. The first run of this script did exactly that and
# put 8.7 GB on it. The thread caps matter for the same reason they do in launch.sh: this node
# has 384 cores, so an unconstrained torch process opens ~384 OpenMP threads and can exhaust
# the container's thread budget out from under the sweep streams.
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false

LOG="logs/recover_orphans.log"
RUNS="dist/data_value/runs"
DRY="${DRY:-0}"
mkdir -p logs

say () { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

if [ "$(pgrep -cf '^bash scripts/recover_orphans\.sh$')" -gt 1 ]; then
  say "another recovery is already running; leaving it alone"
  exit 0
fi

say "scanning for adapter runs trained under sel-chrf with no score"
found=0
while IFS= read -r model_dir; do
  run="$(dirname "$model_dir")"
  case "$run" in *"/sel-chrf/"*) ;; *) continue ;; esac
  [ -f "$run/scores.json" ] && continue
  # Adapter arms only, and said out loud. sel-chrf is *correct* for every seq2seq run: that
  # path generates on dev at each evaluation and really does select on chrF, so moving one
  # out of its sel-chrf directory would relocate a valid result away from where the recipe
  # that produced it says it lives. The first version of this scan matched them too and was
  # saved only by their path reading "lr" where the adapter writes "loralr" -- safety by
  # regex accident, in a script whose whole job is moving directories.
  # Peeled off the front of the path rather than taken by field number. awk -F/ '{print $5}'
  # on dist/data_value/runs/bar-en/lin_blind/llm_lora/... yields the arm, not the model:
  # three leading components shift every index, which would have moved the right directories
  # and then evaluated them with --language runs. The guard below is the cheap check that
  # catches such a slip on the first run instead of after the move.
  rest="${run#*/sel-chrf/}"
  head="${run%/sel-chrf/*}"
  target="$head/$rest"
  rel="${head#"$RUNS/"}"                 # <pair>/<arm>/<model>/<direction>
  pair="${rel%%/*}";      tail1="${rel#*/}"
  arm="${tail1%%/*}";     tail2="${tail1#*/}"
  model="${tail2%%/*}";   direction="${tail2#*/}"
  lang="${pair%%-*}"; pivot="${pair##*-}"
  case "$model" in
    *_lora) ;;
    *) continue ;;                       # seq2seq: sel-chrf is correct, leave it alone
  esac
  case "$direction" in
    to_pivot|from_pivot|both) ;;
    *) say "SKIP $run -- parsed direction as '$direction'; the path layout has changed"
       continue ;;
  esac
  case "$pair" in
    *-*) ;;
    *) say "SKIP $run -- parsed pair as '$pair', which is not <lang>-<pivot>"
       continue ;;
  esac
  # The recipe has to be reconstructed from the path, because that is the only record of it
  # that survives next to the weights. Keys match run_label's suffix order.
  rate="$(echo "$rest" | sed -n 's|.*loralr\([^/]*\).*|\1|p')"
  pat="$(echo "$rest" | sed -n 's|.*pat\([0-9]*\).*|\1|p')"
  ep="$(echo "$rest" | sed -n 's|.*ep\([0-9.]*\)/.*|\1|p')"
  ms="$(echo "$rest" | sed -n 's|.*ms\([0-9]*\).*|\1|p')"
  if [ -z "$rate" ] || [ -z "$ms" ]; then
    say "SKIP $run -- adapter arm, but the recipe cannot be read back off the path"
    continue
  fi
  found=$((found+1))
  say "orphan $found: $pair/$arm/$model/$direction  rate=$rate pat=${pat:-0} ep=${ep:-?} ms=$ms"
  if [ "$DRY" = "1" ]; then
    say "  would move to $target and evaluate"
    continue
  fi
  if [ -e "$target" ]; then
    say "  target already exists; not overwriting it"
  else
    mkdir -p "$(dirname "$target")"
    mv "$run" "$target" && say "  moved to $target"
  fi
  ways="$direction"
  [ "$direction" = "both" ] && ways="to_pivot from_pivot"
  for way in $ways; do
    say "  evaluating $way"
    if python scripts/data_value_experiment.py evaluate \
         --language "$lang" --pivot "$pivot" --arm "$arm" --model "$model" \
         --direction "$direction" --eval-direction "$way" \
         --epochs "${ep:-12.0}" --lora-learning-rate "$rate" \
         --patience "${pat:-0}" --max-steps "$ms" >> "$LOG" 2>&1; then
      say "  scored $way"
    else
      say "  FAILED $way -- see $LOG"
    fi
  done
done < <(find "$RUNS" -type d -name model 2>/dev/null)

say "done; $found orphan(s) handled"
