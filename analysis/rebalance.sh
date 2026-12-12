cd /mnt/nikeghbal/gga
bash scripts/stopstream.sh "25" > /dev/null 2>&1
sleep 5
# Balanced by arm count: 20 / 23 / 19 single-direction arms per stream, every model in each.
env PAPER_PAIRS="bar-en glk-fa frr-de als-de" setsid nohup bash scripts/launch.sh "25" paper_a > /dev/null 2>&1 &
sleep 3
env PAPER_PAIRS="bar-de mzn-en frr-en"        setsid nohup bash scripts/launch.sh "25" paper_b > /dev/null 2>&1 &
sleep 3
env PAPER_PAIRS="glk-en mzn-fa als-en"        setsid nohup bash scripts/launch.sh "25" paper_c > /dev/null 2>&1 &
sleep 40
for p in $(pgrep -f "hcc_arms[.]sh"); do
  echo "  pid $p PAIRS=$(tr '\0' '\n' < /proc/$p/environ | sed -n 's/^PAPER_PAIRS=//p' | head -1)"
done
for l in paper_a paper_b paper_c; do
  echo "$l: $(grep -ac FAILED logs/sweep_$l.log 2>/dev/null) failed | $(grep -a '^=== \|skip\]' logs/sweep_$l.log 2>/dev/null | tail -1 | cut -c1-78)"
done
