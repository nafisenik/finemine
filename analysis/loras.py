import json
from pathlib import Path
for p in sorted(Path("dist/data_value/runs").rglob("training_complete.json")):
    if "llm_lora" not in str(p):
        continue
    d = json.loads(p.read_text())
    dev = d.get("dev") or {}
    chrf = dev.get("best_eval_chrf2pp")
    print(f"{str(p.parent).replace('dist/data_value/runs/',''):66s} "
          f"loralr={d.get('lora_learning_rate')} devloss={dev.get('best_eval_loss'):.3f} "
          f"devchrf={'-' if chrf is None else round(chrf,2)}"
          f"{' (backfilled)' if d.get('dev_chrf_backfilled') else ''}")
