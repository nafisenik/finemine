"""Dump every block-25 (ms3000) scored run as one JSON document for the local PDF builder."""
import json
from pathlib import Path

W = Path("dist/data_value")
out = []
for p in sorted(W.joinpath("runs").rglob("scores.json")):
    if "ms3000" not in str(p):
        continue
    d = json.loads(p.read_text())
    tc = {}
    for up in (p.parent, p.parent.parent):
        f = up / "training_complete.json"
        if f.exists():
            tc = json.loads(f.read_text())
            break
    out.append({
        "path": str(p.parent).split("/runs/")[-1],
        "language": d.get("language"), "pivot": d.get("pivot"), "arm": d.get("arm"),
        "model": d.get("model"), "direction": d.get("direction"),
        "eval_direction": d.get("eval_direction"), "chrf2pp": d.get("chrf2pp"),
        "bleu": d.get("bleu"), "ter": d.get("ter"),
        "train_pairs": tc.get("train_pairs"), "minutes": round((tc.get("seconds") or 0) / 60, 1),
    })
print(json.dumps({"runs": out}, ensure_ascii=False))
