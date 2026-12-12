import json
from pathlib import Path
for p in sorted(Path("dist/data_value/runs").rglob("training_complete.json")):
    if "marian" not in str(p):
        continue
    d = json.loads(p.read_text())
    dev = d.get("dev") or {}
    print(str(p.parent).replace("dist/data_value/runs/", ""),
          "| lr", d.get("learning_rate"), "| do", d.get("dropout"),
          "| ep", d.get("epochs"), "| devchrf", dev.get("best_eval_chrf2pp"))
