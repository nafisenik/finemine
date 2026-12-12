cd /mnt/nikeghbal/gga
bash scripts/stopstream.sh "24" > /dev/null 2>&1
sleep 3
python3 - <<'PYTHON'
import json, shutil
from pathlib import Path
W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
removed = 0
for p in sorted(W.joinpath("runs").rglob("*ms6000*")):
    if not p.is_dir() or p.name != "ms6000":
        continue
    rel = str(p).split("/runs/")[-1].split("/")
    pairs = man.get(f"{rel[0]}/{rel[1]}", {}).get("train") or 0
    if pairs <= 15500:
        # The cap extended these to ~48 epochs instead of capping them at 12. Removed so
        # they re-run under the corrected budget rather than sitting in the table as a
        # different experiment under the same name.
        print(f"  removing {p}  ({pairs:,} pairs)")
        shutil.rmtree(p)
        removed += 1
print(f"removed {removed} over-trained run director{'y' if removed == 1 else 'ies'}")
PYTHON
env BASELINE_MODELS=nllb600m setsid nohup bash scripts/launch.sh "24" baselines > /dev/null 2>&1 &
sleep 25
grep -a "^=== \|FAILED" logs/sweep_baselines.log | tail -3
