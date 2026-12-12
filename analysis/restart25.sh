cd /mnt/nikeghbal/gga
bash scripts/stopstream.sh "25" > /dev/null 2>&1
sleep 5
# The three streams carry the same ONLY, so stopstream matched them all; relaunch each.
env PAPER_MODELS="nllb600m marian" setsid nohup bash scripts/launch.sh "25" paper_small > /dev/null 2>&1 &
sleep 3
env PAPER_MODELS="nllb1b3"         setsid nohup bash scripts/launch.sh "25" paper_1b3   > /dev/null 2>&1 &
sleep 3
env PAPER_MODELS="llm_lora"        setsid nohup bash scripts/launch.sh "25" paper_qwen  > /dev/null 2>&1 &
sleep 35
for p in $(pgrep -f "hcc_arms[.]sh"); do
  echo "  pid $p PAPER_MODELS=$(tr '\0' '\n' < /proc/$p/environ | sed -n 's/^PAPER_MODELS=//p' | head -1)"
done
for l in paper_small paper_1b3 paper_qwen; do
  echo "-- $l: $(grep -ac FAILED logs/sweep_$l.log 2>/dev/null) failed, last: $(grep -a '^=== ' logs/sweep_$l.log 2>/dev/null | tail -1 | cut -c1-80)"
done
