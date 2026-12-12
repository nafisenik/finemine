#!/bin/bash
# Make sure the three block-25 paper streams are running. Idempotent on purpose.
#
# Why idempotent: scripts/hcc.sh retries the whole remote command when ssh returns non-zero,
# and a dropped session counts as non-zero. An earlier version of this script began with
# stopstream + a log rename, so three dropped sessions re-ran it three times -- each run
# killed all three streams, rotated the logs, and relaunched only the first before the
# session died again. Destructive setup behind a retrying transport is the bug, not the
# dropped session. This version only starts what is missing and never kills or renames.
#
# To actually restart a stream (e.g. to pick up a script change), run stopstream.sh by hand
# in one call, then this script in a separate call.
#
# GPU 0 is left alone on purpose. launch.sh pins every stream to GPU 1.
set -u
cd "$(dirname "$0")/.."

pairs_of () {   # PAPER_PAIRS of a running stream, empty if the pid is gone
  tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | sed -n 's/^PAPER_PAIRS=//p' | head -1
}

running_pairs () {
  local pid
  for pid in $(pgrep -f "hcc_arms[.]sh" 2>/dev/null); do pairs_of "$pid"; done
}

start_if_missing () {   # start_if_missing <log-suffix> <pairs>
  if running_pairs | grep -qxF "$2"; then
    echo "already running: $1 [$2]"
    return 0
  fi
  if [ -f "logs/sweep_$1.log" ]; then
    mv "logs/sweep_$1.log" "logs/sweep_$1.$(date -u +%m%dT%H%M).log"
  fi
  PAPER_PAIRS="$2" bash scripts/launch.sh "25" "$1"
  echo "started: $1 [$2]"
}

start_if_missing paper_a "bar-en glk-fa frr-de als-de"
start_if_missing paper_b "bar-de mzn-en frr-en"
start_if_missing paper_c "glk-en mzn-fa als-en"

sleep 5
echo "streams now running:"
for pid in $(pgrep -f "hcc_arms[.]sh"); do echo "  pid=$pid pairs=[$(pairs_of "$pid")]"; done
