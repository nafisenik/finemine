#!/bin/bash
# Pull google/gemma-4-12B-it into the HF cache before block 26 needs it.
#
#   podman exec -d poem bash -lc 'cd /mnt/nikeghbal/gga && setsid nohup \
#       bash scripts/prefetch_gemma.sh > /dev/null 2>&1 < /dev/null &'
#
# Only config.json was cached, so the first sweep run would have had to fetch 23.9 GB -- and
# queue26 starts three streams twenty seconds apart, so all three would have hit that
# download at once, in the middle of the night, with the GPU idle while they waited. This
# costs network and disk only, so it is safe to run while the Qwen column has the card.
#
# The guard is anchored on the full command line. `pgrep -f prefetch_gemma.sh` also matches
# the podman exec wrapper that starts this script, so an unanchored check reports "already
# running" against itself and never starts anything -- which is exactly what happened the
# first time queue26 was armed.
set -u
cd "$(dirname "$0")/.."
LOG="logs/prefetch_gemma.log"
mkdir -p logs

if [ "$(pgrep -cf '^bash scripts/prefetch_gemma\.sh$')" -gt 1 ]; then
  echo "$(date -u +%FT%TZ) another prefetch is already running" >> "$LOG"
  exit 0
fi

{
  echo "=== $(date -u +%FT%TZ) prefetching google/gemma-4-12B-it"
  python - <<'PY'
from huggingface_hub import snapshot_download

# Weights, tokenizer and configs; no .gguf or ONNX variants, which would double the download
# for formats this project never loads.
path = snapshot_download(
    "google/gemma-4-12B-it",
    allow_patterns=["*.safetensors", "*.safetensors.index.json", "*.json", "*.model",
                    "tokenizer*", "*.txt"],
    max_workers=4)
print("cached at", path)
PY
  echo "=== $(date -u +%FT%TZ) exit $?"
  du -sh ~/.cache/huggingface/hub/models--google--gemma-4-12B-it 2>/dev/null
} >> "$LOG" 2>&1
