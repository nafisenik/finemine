import json
from pathlib import Path
a = json.loads(Path("dist/data_value/prepare_manifest.json").read_text())["arms"]
for k in sorted(a):
    pair = k.split("/")[0]
    arm = k.split("/", 1)[1]
    if pair.startswith(("als", "frr")) and ("baseline" in arm or "public" in arm or arm == "human"):
        print("%-58s %8d" % (k, a[k].get("train") or 0))
