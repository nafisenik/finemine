#!/bin/bash
# Start the queued tail blocks the moment the block-25 paper streams are finished, so the GPU
# does not sit idle waiting for someone to notice. One-shot: it fires once, then exits.
#
#   podman exec -d poem bash -lc 'cd /mnt/nikeghbal/gga && setsid nohup \
#       bash scripts/queue_after_paper.sh > /dev/null 2>&1 < /dev/null &'
#
# Two blocks, in this order: 27 (the FineTranslations Wikipedia / non-Wikipedia split, twelve
# NLLB-1.3B runs) and then 26 (the Gemma-4-12B learning-rate sweep, eight runs). The order
# comes from the block list in hcc_arms.sh, which this deliberately does not try to override:
# the dispatch loop walks its own fixed sequence and skips whatever ONLY does not name, so
# ONLY="27 26" runs 27 first only because that list reads 25 27 26.
#
# Why not just append 26 to the running streams' ONLY: a running bash holds the script it
# started with, and the three Qwen streams were launched with ONLY=25. Changing their block
# list means restarting them, which throws away whichever Qwen arm each one is an hour into.
# This waits instead and costs nothing.
#
# Four details that are easy to get wrong here:
#
# 1. The completion marker is remembered on disk, not re-read each tick. restart_paper.sh
#    rotates a stream's log and launch.sh truncates the new one, so "SWEEP COMPLETE"
#    disappears from logs/sweep_paper_a.log every time the watchdog relaunches a stream that
#    has nothing left to do -- which is exactly the state this script is waiting for. Polling
#    the live log alone, the all-three condition would flicker and might never hold on a tick.
#
# 2. dist/data_value/sweep.flag.25 is no use as the signal: FLAG is derived from ONLY, all
#    three streams share ONLY=25, so the first stream to finish writes DONE for all of them.
#
# 3. Counting streams has to mean counting *block-25* streams, read off each process's
#    environment the way restart_paper.sh does it. A bare pgrep for hcc_arms.sh also matches
#    the sweep streams this script starts, and the podman exec wrapper that started anything,
#    so the drain loop would never see zero.
#
# 4. The watchdog is stood down before block 26 starts. Otherwise it keeps relaunching
#    block-25 streams alongside the sweep, each burning a few minutes of GPU to discover it
#    has only skips left.
set -u
cd "$(dirname "$0")/.."

STREAMS="paper_a paper_b paper_c"
# Log suffixes, so these become logs/sweep_tail_a.log and so on.
SWEEP_STREAMS="${SWEEP_STREAMS:-tail_a tail_b tail_c}"
# Both tail blocks run in the same streams rather than in two waves. A stream that finishes
# its share of block 27 moves straight on to block 26 instead of idling until the slowest
# NLLB run is done, and arm()'s per-run lock is what makes three streams on one arm list
# safe. Block 27's own env has to be exported here: launch.sh passes on what it inherits.
# 25 is first on the list so the tail streams re-dispatch the paper arms that have to be
# redone: the adapter path labelled every pooled row with the run's own pivot, so each
# ours_multipivot Qwen run trained on Persian answers under an "into English" prompt and had
# to be deleted. A block-25 pass skips every cell that already has a score in seconds and
# trains only the gaps, so this costs nothing beyond the runs that were thrown away.
#
# 26 is deliberately absent: the Gemma sweep runs on device 0 now, started by hand with
# GPU=0 scripts/launch.sh, concurrently with the paper column rather than behind it. Leaving
# it on this list would have device 1's streams dispatch the same eight arms -- arm()'s lock
# would make that safe rather than duplicated work, but the streams would burn their time
# waiting on a lock instead of finishing block 27.
TAIL_BLOCKS="${TAIL_BLOCKS:-25 27}"
export FT_PAIRS="${FT_PAIRS:-bar-en als-en glk-en}"
export FT_MODELS="${FT_MODELS:-nllb1b3}"
export FT_MIN_PAIRS="${FT_MIN_PAIRS:-100}"
INTERVAL="${QUEUE_INTERVAL:-300}"
LOG="logs/queue_after_paper.log"
WATCHDOG="dist/data_value/WATCHDOG_ON"
SEEN="dist/data_value/queue_after_paper.seen"

say () { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

block25_streams () {   # count of running streams whose ONLY includes block 25
  local pid only n=0
  for pid in $(pgrep -f "hcc_arms[.]sh" 2>/dev/null); do
    only="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^ONLY=//p' | head -1)"
    printf '%s\n' $only | grep -qx 25 && n=$((n+1))
  done
  echo "$n"
}

mkdir -p logs dist/data_value
touch "$SEEN"
say "armed; will run blocks $TAIL_BLOCKS once these report SWEEP COMPLETE:$(printf ' %s' $STREAMS)"

while true; do
  for name in $STREAMS; do
    grep -qxF "$name" "$SEEN" && continue
    if grep -q "SWEEP COMPLETE" "logs/sweep_$name.log" 2>/dev/null; then
      echo "$name" >> "$SEEN"
      say "$name reported SWEEP COMPLETE"
    fi
  done
  waiting=""
  for name in $STREAMS; do
    grep -qxF "$name" "$SEEN" || waiting="$waiting $name"
  done
  [ -z "$waiting" ] && break
  sleep "$INTERVAL"
done

say "block 25 complete on all three streams; standing the watchdog down"
rm -f "$WATCHDOG"

# Let whatever the watchdog started before it was stood down drain, rather than stacking the
# sweep on top of it. A stream with only skips left exits in a couple of minutes; the cap
# means a stuck one delays the sweep by half an hour, not forever.
for _ in $(seq 1 60); do
  [ "$(block25_streams)" -eq 0 ] && break
  sleep 30
done
left="$(block25_streams)"
[ "$left" -eq 0 ] || say "warning: $left block-25 stream(s) still running; starting anyway"

# All three streams get the same arm list and divide it between themselves: arm() claims each
# run with an atomic lock, so block 27's twelve runs and block 26's eight land without this
# script partitioning anything. Partitioning by hand would idle a stream the moment one arm
# finished early.
#
# Backgrounded on purpose. launch.sh ends in `exec setsid nohup bash hcc_arms.sh`, and setsid
# only forks when the caller is already a process-group leader -- which is true when a person
# runs restart_paper.sh through podman exec and false here, where this script is the leader.
# Without the &, the first launch.sh would never return and streams b and c would never start.
for name in $SWEEP_STREAMS; do
  bash scripts/launch.sh "$TAIL_BLOCKS" "$name" &
  say "started sweep stream $name (logs/sweep_$name.log)"
  sleep 20   # stagger the loads; three 24 GB checkpoints arriving at once thrashes the disk
done

sleep 30
say "tail blocks under way; $(pgrep -fc 'hcc_arms[.]sh' || echo 0) stream(s) match. queue26 exiting"
