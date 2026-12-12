#!/bin/bash
# Start the block-26 rate sweep the moment the block-25 paper streams are finished, so the
# GPU does not sit idle waiting for someone to notice. One-shot: it fires once, then exits.
#
#   podman exec -d poem bash -lc 'cd /mnt/nikeghbal/gga && setsid nohup \
#       bash scripts/queue26.sh > /dev/null 2>&1 < /dev/null &'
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
# Log suffixes, so these become logs/sweep_gemma_a.log and so on.
SWEEP_STREAMS="${SWEEP_STREAMS:-gemma_a gemma_b gemma_c}"
INTERVAL="${QUEUE_INTERVAL:-300}"
LOG="logs/queue26.log"
WATCHDOG="dist/data_value/WATCHDOG_ON"
SEEN="dist/data_value/queue26.seen"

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
say "queue26 armed; waiting for SWEEP COMPLETE from:$(printf ' %s' $STREAMS)"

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

# All three sweep streams get the same rate list and divide it between themselves: arm()
# claims each run with an atomic lock, so the eight runs land 3/3/2 without this script
# partitioning anything. Partitioning by hand would idle a stream the moment one rung
# finished early.
#
# Backgrounded on purpose. launch.sh ends in `exec setsid nohup bash hcc_arms.sh`, and setsid
# only forks when the caller is already a process-group leader -- which is true when a person
# runs restart_paper.sh through podman exec and false here, where this script is the leader.
# Without the &, the first launch.sh would never return and streams b and c would never start.
for name in $SWEEP_STREAMS; do
  bash scripts/launch.sh "26" "$name" &
  say "started sweep stream $name (logs/sweep_$name.log)"
  sleep 20   # stagger the loads; three 24 GB checkpoints arriving at once thrashes the disk
done

sleep 30
say "block 26 under way; $(pgrep -fc 'hcc_arms[.]sh' || echo 0) stream(s) match. queue26 exiting"
