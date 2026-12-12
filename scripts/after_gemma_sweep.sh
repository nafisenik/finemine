#!/bin/bash
# One-shot: wait for block 26 to finish on device 0, record what it decided, release the card.
#
#   podman exec -d poem bash -lc 'cd /mnt/nikeghbal/gga && setsid nohup \
#       bash scripts/after_gemma_sweep.sh > /dev/null 2>&1 < /dev/null &'
#
# Device 0 belongs to the rest of the group; this project borrowed it for the Gemma sweep and
# has to give it back without anyone having to remember to. So the release is not a separate
# step a human performs later -- it is the last thing this script does, and it runs whether
# the sweep succeeded, partly failed, or died.
#
# Three things are saved before the card is freed, into dist/data_value/gemma_rate_sweep:
#
#   results.json / results.md  the eight runs with their chrF++, chrF, TER and COMET-22
#   ranking.txt                best_recipe.py's own verdict, the command block 26 prints
#   reasoning.txt              how many hypotheses had a Gemma reasoning channel stripped
#
# That last one is a finding, not housekeeping. Gemma 4 emits <|channel>thought ...
# <channel|> even with thinking off, strip_reasoning removes it before scoring, and the count
# is only ever printed to the stream log -- it is not in scores.json. If the card were freed
# and the logs later rotated, the only evidence that the hypotheses needed cleaning would be
# gone, and "the 12B arm scored X" would be unauditable.
set -u
cd "$(dirname "$0")/.."

GEMMA_STREAMS="${GEMMA_STREAMS:-gemma_a gemma_b gemma_c}"
SWEEP_MODEL="${SWEEP_MODEL:-gemma_lora}"
SWEEP_RATES="${SWEEP_RATES:-1e-5 3e-5 1e-4 3e-4}"
SWEEP_ONLY="${SWEEP_ONLY:-26}"
INTERVAL="${INTERVAL:-300}"
LOG="logs/after_gemma_sweep.log"
# Remembered on disk because launch.sh truncates a stream's log when it starts, so a stream
# that completed and was then relaunched for any reason would lose its own marker.
SEEN="dist/data_value/after_gemma_sweep.seen"
OUT="dist/data_value/gemma_rate_sweep"

mkdir -p logs dist/data_value
say () { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

# Anchored on the full command line: `pgrep -f after_gemma_sweep.sh` also matches the podman
# exec wrapper that starts this, so an unanchored guard reports "already armed" against
# itself and arms nothing.
if [ "$(pgrep -cf '^bash scripts/after_gemma_sweep\.sh$')" -gt 1 ]; then
  say "another waiter is already armed; leaving it alone"
  exit 0
fi

sweep_streams_alive () {
  local pid only n=0
  for pid in $(pgrep -f "hcc_arms[.]sh" 2>/dev/null); do
    only="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^ONLY=//p' | head -1)"
    [ "$only" = "$SWEEP_ONLY" ] && n=$((n + 1))
  done
  echo "$n"
}

total=0
for s in $GEMMA_STREAMS; do total=$((total + 1)); done
say "armed; waiting for blocks $SWEEP_ONLY on:$(printf ' %s' $GEMMA_STREAMS)"

while :; do
  for s in $GEMMA_STREAMS; do
    if grep -q "SWEEP COMPLETE" "logs/sweep_$s.log" 2>/dev/null; then
      grep -qx "$s" "$SEEN" 2>/dev/null || { echo "$s" >> "$SEEN"; say "$s reported complete"; }
    fi
  done
  finished="$(sort -u "$SEEN" 2>/dev/null | wc -l | tr -d ' ')"
  alive="$(sweep_streams_alive)"
  [ "$finished" -ge "$total" ] && { say "all $total streams complete"; break; }
  # Never wait forever. A stream that dies without printing its marker would otherwise hold
  # device 0 for the group indefinitely, which is the one outcome this script exists to
  # prevent -- so a dead sweep is reported and then treated as finished.
  if [ "$alive" = 0 ]; then
    say "WARNING no stream with ONLY=$SWEEP_ONLY is alive, but only $finished of $total \
reported complete; recording what exists and releasing the card anyway"
    break
  fi
  sleep "$INTERVAL"
done

mkdir -p "$OUT"

say "recording results to $OUT"
python3 - "$OUT" "$SWEEP_MODEL" >> "$LOG" 2>&1 <<'PY'
import json, pathlib, sys

out = pathlib.Path(sys.argv[1])
model = sys.argv[2]
runs = pathlib.Path("dist/data_value/runs")

rows = []
for scores in sorted(runs.rglob("scores.json")):
    parts = scores.relative_to(runs).parts
    if len(parts) < 4 or parts[2] != model:
        continue
    data = json.loads(scores.read_text())
    recipe = scores.parent
    meta = {}
    complete = recipe / "training_complete.json"
    if complete.exists():
        meta = json.loads(complete.read_text())
    rows.append({
        "pair": parts[0], "arm": parts[1], "direction": parts[3],
        "path": "/".join(parts[4:-1]),
        # chrf2pp is chrF++ (word_order=2); chrf2 is plain chrF (word_order=0). They differ
        # by a couple of points and the project reports chrF++, so both are written out --
        # reading the wrong one is an easy mistake to make from a file that holds both.
        "chrf_pp": data.get("chrf2pp"), "chrf": data.get("chrf2"),
        "ter": data.get("ter"), "comet22": data.get("comet22"),
        "bleu": data.get("bleu"), "test_pairs": data.get("test_pairs"),
        "lora_learning_rate": meta.get("lora_learning_rate"),
        "group_by_length": meta.get("group_by_length"),
        "effective_batch": meta.get("effective_batch"),
        "gradient_checkpointing": meta.get("gradient_checkpointing"),
        "steps": meta.get("max_steps"), "seconds": meta.get("seconds"),
    })

(out / "results.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n",
                                  encoding="utf-8")

# Titled from the model rather than hardcoded: run against llm_lora as a positive control,
# a hardcoded Gemma heading produced a file that said "Gemma-4-12B" over 98 Qwen rows.
lines = [f"# {model} learning-rate sweep (block 26)", "",
         f"{len(rows)} scored run(s) for model `{model}`.", ""]
# COMET-22 is a key in every scores.json and populated in none of them -- it is on the
# deferred list as a held-out validator -- so the column is only offered when something
# actually filled it, rather than printing a dash 8 times and implying it was measured.
has_comet = any(r["comet22"] is not None for r in rows)
header = "| pair | arm | lr | chrF++ | chrF | TER |"
rule = "|---|---|---|---|---|---|"
if has_comet:
    header += " COMET-22 |"
    rule += "---|"
header += " eff. batch | grouped | min |"
rule += "---|---|---|"
lines += [header, rule]


def num(value, places=2):
    return "-" if value is None else f"{value:.{places}f}"


for row in sorted(rows, key=lambda r: (r["arm"], r["lora_learning_rate"] or 0)):
    minutes = row["seconds"] / 60 if row["seconds"] else None
    cells = [row["pair"], row["arm"],
             str(row["lora_learning_rate"]) if row["lora_learning_rate"] else "-",
             num(row["chrf_pp"]), num(row["chrf"]), num(row["ter"])]
    if has_comet:
        cells.append(num(row["comet22"]))
    cells += [str(row["effective_batch"] or "-"),
              "yes" if row["group_by_length"] else "no", num(minutes, 0)]
    lines.append("| " + " | ".join(cells) + " |")

best = [r for r in rows if r["chrf_pp"] is not None]
if best:
    top = max(best, key=lambda r: r["chrf_pp"])
    lines += ["", f"Best chrF++ overall: **{top['chrf_pp']:.2f}** at lr "
                  f"{top['lora_learning_rate']} on {top['pair']}/{top['arm']}.", ""]
    for arm in sorted({r["arm"] for r in best}):
        same = [r for r in best if r["arm"] == arm]
        pick = max(same, key=lambda r: r["chrf_pp"])
        lines.append(f"- `{arm}`: best lr {pick['lora_learning_rate']} "
                     f"({pick['chrf_pp']:.2f} chrF++ over {len(same)} rung(s))")
else:
    lines += ["", "No run produced a chrF++ score."]

(out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {len(rows)} row(s) to {out}/results.json and results.md")
PY

say "saving the reasoning-channel counts"
{
  echo "# hypotheses with a Gemma reasoning channel stripped before scoring"
  echo "# A non-zero count is a finding: the 12B checkpoint emits <|channel>thought even"
  echo "# with thinking off, and this number is printed only here, never into scores.json."
  for s in $GEMMA_STREAMS; do
    echo "--- $s"
    grep -h "stripped reasoning from" "logs/sweep_$s.log" 2>/dev/null \
      || echo "  none reported (no hypothesis carried a reasoning channel)"
  done
} > "$OUT/reasoning.txt" 2>&1

say "running best_recipe.py"
first_rate="$(echo "$SWEEP_RATES" | awk '{print $1}')"
python3 scripts/best_recipe.py --work dist/data_value --explain --model "$SWEEP_MODEL" \
    --reference glk-en/ours glk-en/human \
    --baseline-kv patience=5 --baseline-kv epochs=12 \
    --baseline-kv "learning_rate=$first_rate" \
    --baseline-kv "lora_learning_rate=$first_rate" > "$OUT/ranking.txt" 2>&1 \
  && say "ranking written to $OUT/ranking.txt" \
  || say "best_recipe.py exited non-zero; its output is still in $OUT/ranking.txt"

# ---- release device 0 -------------------------------------------------------------------
# stopstream matches on the exact ONLY value, so ONLY=25 on device 1 is untouched. After
# SWEEP COMPLETE the streams have already exited by themselves and this is a no-op; it is
# here for the path where one of them stalled.
say "releasing device 0"
bash scripts/stopstream.sh "$SWEEP_ONLY" >> "$LOG" 2>&1

# Stragglers, identified by their own pin rather than by name. A torch process that outlived
# its stream still holds the card, and CUDA_VISIBLE_DEVICES is the only discriminator that
# cannot mistake a device-1 run for a device-0 one -- which matters, because killing the
# wrong one would throw away a paper cell mid-training.
for pid in $(pgrep -f "data_value_experiment[.]py" 2>/dev/null); do
  dev="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
         | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1)"
  if [ "$dev" = "0" ]; then
    say "  killing straggler pid $pid (pinned to device 0)"
    kill -TERM "$pid" 2>/dev/null
  fi
done
sleep 10
for pid in $(pgrep -f "data_value_experiment[.]py" 2>/dev/null); do
  dev="$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
         | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1)"
  [ "$dev" = "0" ] && { say "  pid $pid survived TERM; sending KILL"; kill -KILL "$pid" 2>/dev/null; }
done

# Verified from the driver, not from kill's exit status, and retried because the driver
# reclaims memory a little after the process goes.
for attempt in 1 2 3 4 5 6; do
  used="$(nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null)"
  [ "${used:-1}" = "0" ] && break
  sleep 10
done
say "device 0 now holds ${used:-unknown} MiB"
if [ "${used:-1}" = "0" ]; then
  say "device 0 released"
else
  say "WARNING device 0 still holds ${used} MiB; remaining compute apps:"
  nvidia-smi --id=0 --query-compute-apps=pid,used_memory --format=csv,noheader | tee -a "$LOG"
fi
say "done"
