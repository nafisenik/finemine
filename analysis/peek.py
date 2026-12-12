import json
from pathlib import Path
p = Path("dist/data_value/runs/glk-en/ours/llm_lora/to_pivot/sel-chrf/pat5/ep12/loralr3e-05/training_complete.json")
d = json.loads(p.read_text())
print({k: d.get(k) for k in ("language", "pivot", "arm", "direction", "base", "model")})
print("dev:", d.get("dev"))
print("has model dir:", (p.parent / "model").exists())
