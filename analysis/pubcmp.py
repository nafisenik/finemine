import json
from pathlib import Path
W = Path("dist/data_value")
man = json.loads((W / "prepare_manifest.json").read_text())["arms"]
want = {"ours", "public", "public_prose", "ours_matched_public", "finetrans_clean",
        "ours_matched_finetrans", "lin_blind", "human", "ours_matched_human"}
best = {}
for p in sorted(W.joinpath("runs").rglob("scores.json")):
    rel = str(p.parent).split("/runs/")[-1].split("/")
    pair, arm, model, direction = rel[0], rel[1], rel[2], rel[3]
    if arm not in want or model != "nllb600m":
        continue
    d = json.loads(p.read_text())
    key = (pair, direction, arm)
    variant = "/".join(rel[4:]) or "base"
    # keep the best-recipe run where it exists, else the base run
    rank = (2 if "lr0.0005" in variant else 1 if variant != "base" else 0)
    if key not in best or rank > best[key][0]:
        best[key] = (rank, d.get("chrf2pp"), variant)
pairs = sorted({k[0] for k in best})
for pair in pairs:
    for direction in ("to_pivot", "from_pivot"):
        rows = {k[2]: v for k, v in best.items() if k[0] == pair and k[1] == direction}
        if not rows:
            continue
        print(f"--- {pair} {direction}")
        for arm in sorted(rows, key=lambda a: -(rows[a][1] or 0)):
            n = man.get(f"{pair}/{arm}", {}).get("train")
            print(f"     {arm:24s} {('%6d' % n) if n else '     -'} pairs  "
                  f"chrF++ {rows[arm][1]:6.2f}   [{rows[arm][2]}]")
