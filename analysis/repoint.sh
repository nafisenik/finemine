cd /mnt/nikeghbal/gga
# Three streams over one block each, split by model so the slowest model does not hold up
# the table that every other model's row is compared against.
for only in "12 22 23" "24" "20 15"; do
  bash scripts/stopstream.sh "$only" > /dev/null 2>&1
done
sleep 4
env PAPER_MODELS="nllb600m marian"  setsid nohup bash scripts/launch.sh "25" paper_small > /dev/null 2>&1 &
sleep 3
env PAPER_MODELS="nllb1b3"          setsid nohup bash scripts/launch.sh "25" paper_1b3   > /dev/null 2>&1 &
sleep 3
env PAPER_MODELS="llm_lora"         setsid nohup bash scripts/launch.sh "25" paper_qwen  > /dev/null 2>&1 &
sleep 40
for p in $(pgrep -f "hcc_arms[.]sh"); do
  echo "  pid $p ONLY=$(tr '\0' '\n' < /proc/$p/environ | sed -n 's/^ONLY=//p' | head -1) PAPER_MODELS=$(tr '\0' '\n' < /proc/$p/environ | sed -n 's/^PAPER_MODELS=//p' | head -1)"
done
echo
for l in paper_small paper_1b3 paper_qwen; do
  echo "-- $l: $(grep -ac FAILED logs/sweep_$l.log 2>/dev/null) failed"
  grep -a "^=== \|^#####" "logs/sweep_$l.log" 2>/dev/null | tail -2
done
