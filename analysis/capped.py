"""Which runs trained under a step cap that was larger than 12 epochs would have been."""
import json
from pathlib import Path
W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
for p in sorted(W.joinpath("runs").rglob("training_complete.json")):
    if "ms6000" not in str(p):
        continue
    rel = str(p.parent).split("/runs/")[-1].split("/")
    pairs = man.get(f"{rel[0]}/{rel[1]}", {}).get("train") or 0
    d = json.loads(p.read_text())
    flag = "EXTENDED" if pairs <= 15500 else "capped"
    print(f"  {flag:9s} {rel[0]}/{rel[1]:28s} {rel[2]:9s} {rel[3]:11s} "
          f"{pairs:7,} pairs  {(d.get('seconds') or 0)/60:5.1f} min")
