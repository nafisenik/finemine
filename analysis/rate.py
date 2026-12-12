"""Measured throughput since the pair-split rebalance, and what it implies."""
import json, time
from pathlib import Path
W = Path("dist/data_value")
runs = []
for p in W.joinpath("runs").rglob("training_complete.json"):
    if "ms3000" not in str(p):
        continue
    d = json.loads(p.read_text())
    runs.append(((d.get("seconds") or 0) / 60, p.stat().st_mtime))
runs.sort(key=lambda r: r[1])
if runs:
    span = (runs[-1][1] - runs[0][1]) / 3600
    print(f"{len(runs)} runs finished over {span:.1f} h -> "
          f"{len(runs)/max(span,0.01):.1f} runs/hour on 3 streams")
    mins = sorted(r[0] for r in runs)
    print(f"training minutes per run: min {mins[0]:.0f}, median {mins[len(mins)//2]:.0f}, "
          f"max {mins[-1]:.0f}")
    rate = len(runs) / max(span, 0.01)
    for remaining in (300,):
        print(f"remaining ~{remaining} runs -> {remaining/rate:.0f} h = "
              f"{remaining/rate/24:.1f} days at this rate")
        print(f"  with a 2,000-update budget (training ~33% shorter): "
              f"{remaining/(rate*1.3)/24:.1f} days")
        print(f"  and with Qwen on headline arms only (~260 runs): "
              f"{260/(rate*1.3)/24:.1f} days")
