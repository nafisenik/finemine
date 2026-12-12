import json
from pathlib import Path
for arm in ("human", "ours"):
    p = Path(f"dist/data_value/runs/glk-en/{arm}/marian/to_pivot/sel-chrf/pat5/ep12/lr0.0003/dev_curve.json")
    d = json.loads(p.read_text())
    print(f"--- {arm}: {len(d['history'])} evaluations")
    for e in d["history"]:
        print(f"   epoch {e.get('epoch'):5}  loss {e.get('eval_loss'):.3f}  "
              f"chrf2pp {e.get('eval_chrf2pp')}")
    print("   keys:", sorted(k for k in d if k != "history"))
