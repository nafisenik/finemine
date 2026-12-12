#!/bin/bash
# One-shot: start block 30 on device 1 the moment block 27 lets go of it.
#
#   podman exec -d poem bash -lc 'cd /mnt/nikeghbal/gga && setsid nohup \
#       bash scripts/queue_wordmatched.sh > /dev/null 2>&1 < /dev/null &'
#
# Block 30 reads Wikipedia against non-Wikipedia inside FineTranslations at equal text, and it
# cannot ride along in the running streams: those were launched with ONLY="25 27" and a running
# bash holds the block list it started with. Restarting them to add a block would throw away
# whichever FineTranslations arm each one is up to, and those arms take over two hours each.
#
# It also does not squeeze in beside them. Device 1 had 42 GB free against a measured 31-36 GB
# per NLLB-1.3B FineTranslations stream, so a fourth stream would run on about 6 GB of margin
# on exactly the arms whose 179-word records drive activation memory up. An OOM there does not
# only lose the new block; it can take a block-27 cell down with it. Waiting costs nothing.
#
# Device 0 is deliberately not used. It was borrowed for the Gemma sweep with explicit
# permission and handed back; the standing instruction is to leave it free for the rest of the
# group, so the cheaper option here is not this script's to take.
set -u
cd "$(dirname "$0")/.."

WAIT_BLOCK="${WAIT_BLOCK:-27}"
# Block 30, not 29. Both cut FineTranslations by word count, but they answer different
# questions and only one of them is answerable.
#
# 29 sets the corpus against ours. Even at equal words those two differ in segmentation (our
# sentences against their paragraphs), in source domain, and in who did the translating -- a
# word budget removes one of three confounds and leaves two, so the cell cannot support a
# claim either way. The arms are built and on disk; add 29 here to run them if that changes.
#
# 30 sets FineTranslations against itself: one corpus, one filtering pipeline, one translation
# system, the same 149-199-word paragraph records, and now equal text. The source domain is
# the only thing left free, which is what makes "does Wikipedia or the open web train a better
# model" a question this experiment can actually answer.
RUN_BLOCKS="${RUN_BLOCKS:-30}"
WM_STREAMS="${WM_STREAMS:-wm_a wm_b wm_c}"
export FT_PAIRS="${FT_PAIRS:-bar-en als-en glk-en}"
export FT_MODELS="${FT_MODELS:-nllb1b3}"
INTERVAL="${QUEUE_INTERVAL:-300}"
LOG="logs/queue_wordmatched.log"
WATCHDOG="dist/data_value/WATCHDOG_ON"

mkdir -p logs dist/data_value
say () { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

# Anchored: `pgrep -f queue_wordmatched.sh` also matches the podman exec wrapper that starts
# this, so an unanchored guard reports "already armed" against itself and arms nothing.
if [ "$(pgrep -cf '^bash scripts/queue_wordmatched\.sh$')" -gt 1 ]; then
  say "another waiter is already armed; leaving it alone"
  exit 0
fi

block_streams () {   # count of running streams whose ONLY names $WAIT_BLOCK
  local pid only n=0
  for pid in $(pgrep -f "hcc_arms[.]sh" 2>/dev/null); do
    only="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^ONLY=//p' | head -1)"
    printf '%s\n' $only | grep -qx "$WAIT_BLOCK" && n=$((n + 1))
  done
  echo "$n"
}

say "armed; waiting for every stream carrying block $WAIT_BLOCK to exit, then running $RUN_BLOCKS"

# Counting processes rather than log markers, unlike queue_after_paper.sh. That script waited
# on "SWEEP COMPLETE" because a watchdog kept relaunching its streams and truncating their
# logs; here the watchdog is already down and the streams exit for good, so their absence is
# the honest signal and it cannot flicker.
while :; do
  n="$(block_streams)"
  [ "$n" -eq 0 ] && break
  say "still $n stream(s) on block $WAIT_BLOCK; waiting"
  sleep "$INTERVAL"
done

say "block $WAIT_BLOCK has released device 1"

# If the watchdog were somehow back up it would relaunch ONLY="25 27" streams on top of these
# and both would contend for the card. Reported rather than silently removed: standing it down
# is queue_after_paper.sh's business, and a watchdog that is unexpectedly alive means something
# upstream restarted that this script should not paper over.
[ -e "$WATCHDOG" ] && say "WARNING $WATCHDOG exists; block-25/27 streams may be relaunched"

# Three streams share one arm list and divide it between themselves through arm()'s per-run
# lock. Three runs here, one per pair, and glk-en's is tiny -- its Wikipedia half is 83,758
# English words, so the matched non-Wikipedia arm is a few hundred records. Partitioning by
# hand would leave a stream idle within minutes, and the list is meant to grow.
#
# Backgrounded on purpose: launch.sh ends in `exec setsid nohup bash hcc_arms.sh`, and setsid
# only forks when the caller is already a process-group leader, which this script is. Without
# the &, the first launch.sh would never return and streams b and c would never start.
for name in $WM_STREAMS; do
  bash scripts/launch.sh "$RUN_BLOCKS" "$name" &
  say "started stream $name (logs/sweep_$name.log)"
  sleep 20   # stagger the loads; three 1.3B checkpoints arriving at once thrashes the disk
done

sleep 30
say "block $RUN_BLOCKS under way; $(pgrep -cf 'hcc_arms[.]sh' || echo 0) stream(s) match. exiting"
