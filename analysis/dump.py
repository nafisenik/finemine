"""Emit every scored run as one compact JSON document, for the local report builder."""
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from data_value_experiment import run_variant

W = Path("dist/data_value")
out = []
for p in sorted((W / "runs").rglob("scores.json")):
    r = json.loads(p.read_text())
    out.append({k: r.get(k) for k in
                ("language", "pivot", "arm", "model", "direction", "trained_on",
                 "chrf2pp", "chrf2", "bleu", "ter", "length_ratio", "sentences",
                 "train_pairs", "recipe")}
               | {"variant": run_variant(r) or ""})
sizes = {}
for f in sorted((W / "arms").glob("*/*/train.jsonl")):
    sizes[f"{f.parent.parent.name}/{f.parent.name}"] = sum(1 for _ in f.open())
print(json.dumps({"runs": out, "arm_sizes": sizes}, ensure_ascii=False))
