#!/bin/bash
# Stop one sweep stream, identified by its ONLY set, leaving the others alone.
#
#   bash stopstream.sh "21 12"
#
# Matching on the environment rather than the command line is the point. Every stream runs
# the same argv ("bash scripts/hcc_arms.sh"), so `pkill -f` cannot tell them apart -- and it
# also matches the shell carrying the pattern, which has twice now killed the caller instead
# of the target. Running from a file keeps the pattern off any command line.
#
# The report is taken from a re-scan, not from kill's exit status. The first version counted
# successful kills, printed "stopped 0 process group(s)" while in fact having killed the
# stream, and sent me looking for an OOM that never happened: the sweep log and the per-run
# stderr both just stopped mid-progress-bar with no error, which looks exactly like a crash.
# A kill tool that under-reports is worse than no tool, because the next thing you do is
# distrust the evidence instead of the tool.
set -u
want="${1:?usage: stopstream.sh \"<ONLY set>\"}"

only_of () {
  tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | sed -n 's/^ONLY=//p' | head -1
}

matching () {
  local pid
  for pid in $(pgrep -f "hcc_arms[.]sh" 2>/dev/null); do
    [ "$(only_of "$pid")" = "$want" ] && echo "$pid"
  done
}

before=$(matching | wc -l | tr -d ' ')
if [ "$before" = 0 ]; then
  echo "stopstream: nothing running with ONLY=$want"
else
  for pid in $(matching); do
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$pgid" ] && kill -TERM "-$pgid" 2>/dev/null
  done
  sleep 6
  for pid in $(matching); do
    pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
    [ -n "$pgid" ] && kill -KILL "-$pgid" 2>/dev/null
  done
  sleep 2
  after=$(matching | wc -l | tr -d ' ')
  echo "stopstream: ONLY=$want had $before process(es), $after left after TERM then KILL"
fi

echo "--- streams still running ---"
found=0
for pid in $(pgrep -f "hcc_arms[.]sh" 2>/dev/null); do
  echo "  pid $pid ONLY=$(only_of "$pid")"
  found=1
done
[ "$found" = 1 ] || echo "  none"
