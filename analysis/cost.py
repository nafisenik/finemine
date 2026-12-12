"""Measured GPU time per run, grouped by the experiment that asked for it."""
import json, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant

W = Path("dist/data_value/runs")
rows = []
for sc in W.rglob("scores.json"):
    tc = sc.parent / "training_complete.json"
    meta = json.loads(sc.read_text())
    secs = None
    if tc.exists():
        secs = json.loads(tc.read_text()).get("seconds")
    rows.append({"language": meta["language"], "pivot": meta["pivot"], "arm": meta["arm"],
                 "model": meta["model"], "direction": meta["direction"],
                 "variant": run_variant(meta) or "", "seconds": secs,
                 "train_pairs": meta.get("train_pairs")})
print(json.dumps(rows))
