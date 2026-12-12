cd /local/home/nikeghbal/gga
echo "--- per-run failed.log for the marian arm ---"
f=dist/data_value/runs/glk-en/ours/marian/to_pivot/failed.log
if [ -f "$f" ]; then tail -20 "$f"; else echo "no failed.log (arm() removes it on success)"; fi
echo "--- any CUDA/OOM text in the ladder log ---"
grep -iE 'cuda|out of memory|traceback|killed|error' logs/sweep_ladder.log | tail -8 || echo "none"
echo "--- ladder log last modified ---"
ls -l --time-style=+%H:%M:%S logs/sweep_ladder.log
date -u +%H:%M:%S
