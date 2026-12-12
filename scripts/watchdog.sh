#!/bin/bash
# Keep the three paper streams running, so a finished stream does not leave the GPU idle.
#
# Why this exists: als_en printed SWEEP COMPLETE at 20:48 and the next three streams were not
# started until 07:49 the following morning -- eleven hours of an idle H200, because the only
# thing watching the queue was a person asking "news?". A stream that ends is normal; nothing
# noticing is the bug.
#
# It delegates to restart_paper.sh, which is idempotent: it starts only streams that are not
# running and never kills or renames anything. So a tick with all three alive does nothing.
#
# Controlled by a flag file rather than by killing the watchdog, because the watchdog is the
# thing most likely to be forgotten:
#
#   touch  dist/data_value/WATCHDOG_ON    # relaunch missing streams on each tick
#   rm     dist/data_value/WATCHDOG_ON    # stand down, e.g. while a priority job has the GPU
#
# Standing down matters: during the als re-runs the three paper streams were deliberately
# stopped, and a watchdog without an off switch would have fought that decision every tick.
set -u
cd "$(dirname "$0")/.."

FLAG="dist/data_value/WATCHDOG_ON"
INTERVAL="${WATCHDOG_INTERVAL:-600}"
LOG="logs/watchdog.log"

say () { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }

say "watchdog started, interval ${INTERVAL}s, flag $FLAG"
while true; do
  if [ -f "$FLAG" ]; then
    running="$(pgrep -fc "hcc_arms[.]sh" 2>/dev/null || echo 0)"
    if [ "$running" -lt 3 ]; then
      say "only $running stream(s) running; calling restart_paper.sh"
      bash scripts/restart_paper.sh >> "$LOG" 2>&1
    fi
  fi
  sleep "$INTERVAL"
done
