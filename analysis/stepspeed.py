"""Attribute each finished adapter run's training speed to its arm, to tell two causes apart.

Three concurrent Qwen runs measured ~0.23 steps/s each where one earlier run measured 0.74.
Either the card is saturated and concurrency just divides it -- in which case fewer streams
would finish the column no slower -- or step time tracks how many tokens an arm's sentences
carry, in which case stream count is irrelevant and the big arms are simply expensive. Those
two have opposite consequences for whether to restart the streams, so guessing is not good
enough.

Reads the sweep logs: each run prints "=== <time> <tag> recipe:..." when it starts and a
train_steps_per_second line when it finishes, so pairing them attributes the speed. Arm sizes
come from the prepared arms. Run with no arguments from the gga root.
"""
import glob
import json
import pathlib
import re

START = re.compile(r"^=== (\d\d:\d\d:\d\d) (\S+/\S+/\S+/\S+) recipe:(.*)$")
SPEED = re.compile(r"'train_steps_per_second': '([\d.]+)'")
RUNTIME = re.compile(r"'train_runtime': '([\d.]+)'")

sizes = {}
for path in glob.glob("dist/data_value/arms/*/*/train.jsonl"):
    parts = path.split("/")
    with open(path, "rb") as handle:
        sizes[(parts[3], parts[4])] = sum(1 for _ in handle)

rows = []
for log in sorted(glob.glob("logs/sweep_paper_*.log")):
    current = None
    text = pathlib.Path(log).read_text(encoding="utf-8", errors="replace")
    for line in text.replace("\r", "\n").splitlines():
        hit = START.match(line)
        if hit:
            current = hit.group(2)
            continue
        if current and "train_steps_per_second" in line:
            speed = SPEED.search(line)
            runtime = RUNTIME.search(line)
            pair, arm, model, direction = current.split("/")
            if model.endswith("_lora") and speed:
                rows.append((float(speed.group(1)),
                             float(runtime.group(1)) if runtime else None,
                             pair, arm, sizes.get((pair, arm))))
            current = None

print(f"{'steps/s':>8}  {'minutes':>7}  {'train pairs':>11}  arm")
for speed, runtime, pair, arm, size in sorted(rows):
    print(f"{speed:8.3f}  {runtime / 60 if runtime else 0:7.1f}  "
          f"{size if size else 0:11,}  {pair}/{arm}")
if rows:
    fast = [r for r in rows if (r[4] or 0) < 20000]
    slow = [r for r in rows if (r[4] or 0) >= 20000]
    for name, group in (("arms under 20k pairs", fast), ("arms over 20k pairs", slow)):
        if group:
            mean = sum(r[0] for r in group) / len(group)
            print(f"{name}: n={len(group)}, mean {mean:.3f} steps/s")
