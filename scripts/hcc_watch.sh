#!/bin/bash
# Progress report for the data-value sweep on hcc. Run it from the repo:
#
#   scripts/hcc_watch.sh            one report
#   scripts/hcc_watch.sh -f         repeat every 10 minutes until the sweep finishes
#   WATCH_EVERY=300 scripts/hcc_watch.sh -f
#
# Everything is aggregated on the server and only the summary comes back. Pulling the raw
# logs would drag megabytes of progress bars through the tunnel for a dozen useful lines
# (CONNECT.md section 2: aggregate remotely, print the summary).
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
EVERY="${WATCH_EVERY:-600}"
FOLLOW=0
[ "${1:-}" = "-f" ] && FOLLOW=1

report () {
cat <<'REMOTE' | "$HERE/hcc.sh"
cd /local/home/nikeghbal/gga 2>/dev/null || { echo "workspace missing"; exit 0; }

sweep=$(podman exec poem bash -lc 'pgrep -f "hcc_arm[s]\.sh" >/dev/null && echo running || echo idle' 2>/dev/null)
chain=$(podman exec poem bash -lc 'pgrep -f "chain_bidirectiona[l]" >/dev/null && echo armed || echo done' 2>/dev/null)
now=$(podman exec poem bash -lc 'pgrep -af "data_value_experimen[t].py" | head -1' 2>/dev/null \
      | sed -E 's/.*--language ([a-z]+) --pivot ([a-z]+) --arm ([a-z0-9_]+).*--direction ([a-z_]+).*/\1-\2 \3 \4/; s/^[0-9]+ .*python3/(starting)/')

scored=$(find dist/data_value/runs -name scores.json 2>/dev/null | wc -l)
trained=$(find dist/data_value/runs -name training_complete.json 2>/dev/null | wc -l)
errors=$(grep -cE "ValueError|Traceback|invalid choice" logs/train.log 2>/dev/null | head -1)
errors=${errors:-0}
started=$(stat -c %y logs/train.log 2>/dev/null | cut -c1-16)
fresh=$(( ( $(date +%s) - $(stat -c %Y logs/train.log 2>/dev/null || echo 0) ) / 60 ))

echo "sweep=$sweep  chain=$chain  trained=$trained  scored=$scored  errors=$errors"
echo "log last written ${fresh}m ago   |   now: ${now:-(between arms)}"
[ dist/data_value/sweep.flag -nt logs/train.log ] 2>/dev/null && echo "SWEEP COMPLETE (flag newer than log)"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed 's/^/gpu /'

echo
python3 - <<'PY'
import json, glob, collections
rows=[]
for path in sorted(glob.glob("dist/data_value/runs/**/scores.json", recursive=True)):
    try: rows.append(json.load(open(path)))
    except Exception: pass
if not rows:
    raise SystemExit("no scored arms yet")
rows.sort(key=lambda r:(r["language"], r["pivot"], r.get("trained_on",r["direction"]),
                        r["direction"], -r["chrf2pp"]))
head=f"{'lang':4s} {'piv':3s} {'arm':21s} {'model':9s} {'trained':10s} {'scored':10s} {'chrF++':>7s} {'chrF2':>6s} {'BLEU':>5s} {'PARME':>6s}"
print(head); print("-"*len(head))
group=None
for r in rows:
    key=(r["language"], r["pivot"], r.get("trained_on", r["direction"]))
    if group is not None and key!=group: print()
    group=key
    parme = (r.get("by_test_source") or {}).get("parme")
    # Gilaki and Mazanderani carry a PARME column, the only score with a published rival;
    # the other languages leave it blank rather than show a number that means something else.
    parme_cell = f"{parme['chrf2']:6.2f}" if parme else "     -"
    print(f"{r['language']:4s} {r['pivot']:3s} {r['arm']:21s} {r['model']:9s} "
          f"{r.get('trained_on', r['direction']):10s} {r['direction']:10s} "
          f"{r['chrf2pp']:7.2f} {r['chrf2']:6.2f} {r['bleu']:5.2f} {parme_cell}")
print()
print(f"{len(rows)} arms scored")
PY
REMOTE
}

if [ "$FOLLOW" -eq 1 ]; then
  while true; do
    echo "===== $(date '+%H:%M:%S') ====="
    out=$(report); printf '%s\n' "$out"
    printf '%s\n' "$out" | grep -q "sweep=idle" && printf '%s\n' "$out" | grep -q "chain=done" && {
      echo "both passes finished"; break; }
    sleep "$EVERY"
  done
else
  report
fi
