#!/bin/bash
# Run the data-value experiment on the TUM hcc node, inside the poem container.
#
# Launched as ONE server-side script rather than a series of ssh calls: back-to-back
# `ssh host "launch ..."` reuse the ControlMaster socket and clobber each other's arguments,
# which has already cost us three identical jobs once (CONNECT.md section 3).
#
# Everything lives under /local/home/nikeghbal -- never /home/<user> -- and the container sees
# the same files at /mnt/nikeghbal. Jobs are detached with setsid+nohup so they survive the
# SSH session, and progress is written to a log on the host filesystem so it can be read back
# even after the container stops.
#
# One GPU only. The house rule is not to occupy both unless the job needs both, and this one
# does not: the arms are small models trained in sequence.
set -u

HOST_ROOT=/local/home/nikeghbal/gga
BOX_ROOT=/mnt/nikeghbal/gga
GPU="${GPU:-1}"                 # GPU 1; GPU 0 has been the busy one
STAGE="${STAGE:-all}"
LANGS="${LANGS:-glk bar}"

mkdir -p "$HOST_ROOT"/{scripts,logs,dist,cache}

podman start poem >/dev/null 2>&1
sleep 3

# Dependencies. The pytorch container ships torch and CUDA; the rest is small and is
# installed once into the container's site-packages.
podman exec poem bash -lc "
  python3 -c 'import transformers, sacrebleu, pyarrow, huggingface_hub' 2>/dev/null ||
  pip install --quiet transformers accelerate sacrebleu pyarrow huggingface_hub sentencepiece
" >> "$HOST_ROOT/logs/setup.log" 2>&1

run_stage () {
  local name="$1"; shift
  podman exec -d poem bash -lc "
    cd $BOX_ROOT &&
    export HF_HOME=/mnt/nikeghbal/hf &&
    export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false &&
    export CUDA_VISIBLE_DEVICES=$GPU &&
    setsid nohup python3 scripts/data_value_experiment.py $* \
      >> logs/$name.log 2>&1 </dev/null &
  "
}

case "$STAGE" in
  prepare)
    # CPU only, but it downloads every rival corpus, so it runs detached like the rest.
    run_stage prepare "prepare --languages $LANGS"
    echo "launched prepare for: $LANGS"
    ;;
  train)
    # One arm at a time on one GPU. A server-side loop, not one ssh per arm.
    podman exec -d poem bash -lc "
      cd $BOX_ROOT &&
      export HF_HOME=/mnt/nikeghbal/hf CUDA_VISIBLE_DEVICES=$GPU &&
      export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false &&
      setsid nohup bash scripts/hcc_arms.sh >> logs/train.log 2>&1 </dev/null &
    "
    echo 'launched the arm sweep; poll logs/train.log and dist/data_value/runs/**/scores.json'
    ;;
  report)
    podman exec poem bash -lc "cd $BOX_ROOT && python3 scripts/data_value_experiment.py report"
    ;;
  status)
    echo "--- gpu"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
    echo "--- running"
    podman exec poem bash -lc "pgrep -af data_value_experiment || echo none"
    echo "--- finished arms"
    find "$HOST_ROOT/dist/data_value/runs" -name scores.json 2>/dev/null | wc -l
    echo "--- last log lines"
    tail -4 "$HOST_ROOT"/logs/*.log 2>/dev/null
    ;;
  *)
    echo "STAGE must be one of prepare|train|report|status" >&2
    exit 2
    ;;
esac
