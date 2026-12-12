cd /mnt/nikeghbal/gga
date -u +"now %FT%H:%M:%SZ"
echo
echo "=== GPUs (whole node) ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo
echo "=== compute processes on the node ==="
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
echo
echo "=== our streams ==="
for p in $(pgrep -f "hcc_arms[.]sh"); do
  echo "  stream pid $p  ONLY=$(tr '\0' '\n' < /proc/$p/environ | sed -n 's/^ONLY=//p' | head -1)"
done
echo
echo "=== our training/eval processes ==="
ps -eo pid,etime,args | grep -a "[d]ata_value_experiment.py" \
  | sed 's/python3 scripts\/data_value_experiment.py //' | cut -c1-150
echo
echo "=== last dispatch per stream ==="
for log in sweep_main sweep_ladder sweep_baselines; do
  printf "  %-16s " "$log"
  grep -a "^=== " "logs/$log.log" 2>/dev/null | tail -1 | cut -c1-120
done
