"""Measured training speed of the Qwen runs in flight, from each stream's own log."""
import re
import time
from pathlib import Path

MAX_STEPS = 3000
for name in ("paper_a", "paper_b", "paper_c"):
    path = Path("logs") / f"sweep_{name}.log"
    if not path.exists():
        continue
    text = path.read_text(errors="replace")
    heads = [m for m in re.finditer(r"^=== (\d\d:\d\d:\d\d) (\S+)", text, re.M)]
    if not heads:
        continue
    last = heads[-1]
    tail = text[last.end():]
    # logging_steps=50, so each loss line is 50 optimizer steps.
    losses = re.findall(r"'loss': '([\d.]+)'.*?'epoch': '([\d.]+)'", tail)
    lrs = re.findall(r"'learning_rate': '([\deE.+-]+)'", tail)
    steps = len(losses) * 50
    started = last.group(1)
    hh, mm, ss = (int(x) for x in started.split(":"))
    now = time.gmtime()
    elapsed = (now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec) - (hh * 3600 + mm * 60 + ss)
    if elapsed < 0:
        elapsed += 86400
    rate = steps / elapsed if elapsed and steps else 0
    print(f"{name}: {last.group(2)}")
    print(f"  started {started}Z, elapsed {elapsed/60:.1f} min, ~{steps} steps logged")
    if rate:
        print(f"  {rate:.2f} steps/s -> {MAX_STEPS/rate/60:.0f} min for {MAX_STEPS} steps")
    if lrs:
        print(f"  last lr {lrs[-1]}, epoch {losses[-1][1] if losses else '?'}")
