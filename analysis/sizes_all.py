import json
from pathlib import Path
a = json.loads(Path("dist/data_value/prepare_manifest.json").read_text())["arms"]
out = {}
for k, v in a.items():
    pair, _, arm = k.partition("/")
    out.setdefault(pair, {})[arm] = v.get("train") or 0
print(json.dumps(out))
