echo "--- host memory ---"
free -g | head -2
echo "--- recent OOM kills (host dmesg) ---"
(dmesg 2>/dev/null | grep -iE 'out of memory|oom-kill|killed process' | tail -5) || echo "dmesg not readable"
echo "--- container memory limit ---"
podman stats --no-stream --format "{{.Name}} {{.MemUsage}} {{.MemPerc}}" 2>/dev/null || echo "stats unavailable"
echo "--- did the marian 1e-4 run finish? ---"
d=/local/home/nikeghbal/gga/dist/data_value/runs/glk-en/ours/marian/to_pivot/sel-chrf/pat5/ep12/lr0.0001
ls -l "$d" 2>/dev/null || echo "no such run dir"
