#!/bin/bash
# Launch one sweep stream.  bash scripts/launch.sh "<ONLY set>" <log-suffix>
#
# GPU=0 bash scripts/launch.sh "26" gemma_a   pins the stream to the other card.
set -u
cd "$(dirname "$0")/.."
export ONLY="${1:?usage: launch.sh \"<blocks>\" <log-suffix>}"
# Device 1 is this project's card and stays the default, so every existing caller keeps its
# behaviour. GPU=0 is an explicit, per-stream override: the Gemma sweep runs there while the
# paper column still has device 1, which is the only reason both cards are in use. Per
# CONNECT.md the group expects both to be occupied only when needed, so this is opt-in rather
# than a round-robin.
export CUDA_VISIBLE_DEVICES="${GPU:-1}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# This node has 384 cores, so each torch process opens ~384 OpenMP threads by default. Two
# streams plus one extra probe was enough to exhaust the container's thread budget: every run
# died in three seconds with "libgomp: Thread creation failed: Resource temporarily
# unavailable", which arm() reported as a bare "[FAILED train]" with no reason, and sixteen
# marian runs of block 12 were lost that way. These jobs are GPU-bound; eight CPU threads is
# plenty, and it leaves room for several streams.
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
exec setsid nohup bash scripts/hcc_arms.sh > "logs/sweep_${2:-$(echo "$ONLY" | tr ' ' '_')}.log" 2>&1
