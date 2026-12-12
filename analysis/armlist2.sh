cd /mnt/nikeghbal/gga
python3 - <<'PYTHON'
import json, re
from pathlib import Path
src = Path("scripts/hcc_arms.sh").read_text()
man = json.loads(Path("dist/data_value/prepare_manifest.json").read_text())["arms"]
pairs_of = lambda p, a: (man.get(f"{p}/{a}", {}).get("train") or 0)
rival = dict(re.findall(r'RIVAL_([a-z]+)_([a-z]+)="(\w+)"', src) and
             [(f"{m[0]}-{m[1]}", m[2]) for m in
              re.findall(r'RIVAL_([a-z]+)_([a-z]+)="(\w+)"', src)])
matched = {"human": "ours_matched_human", "lin_blind": "ours_matched_lin",
           "public_prose": "ours_matched_public"}
base = [b for b in re.search(r'BASELINE_ARMS="([^"]+)"', src).group(1).split()
        if b != "\\" and b != "baseline_tatoeba"]
pairs = re.search(r'FIVE_PAIRS="([^"]+)"', src).group(1).split()
for pair in pairs:
    arms = ["ours"]
    r = rival[pair]
    if pairs_of(pair, r) >= 1000:
        arms += [r, matched[r]]
    for b in base:
        if pairs_of(pair, b) >= 1000:
            arms += [b, f"ours_matched_{b}"]
    print(f"--- {pair}  ({len(arms)} arms)")
    for a in arms:
        kind = ("OURS, full size" if a == "ours" else
                "ours, sampled to match" if a.startswith("ours_matched") else "rival")
        print(f"      {a:40s} {pairs_of(pair, a):7,} pairs   {kind}")
PYTHON
