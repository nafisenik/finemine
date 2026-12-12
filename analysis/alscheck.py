"""Did the gsw_Latn tag actually get added and seeded, and what do the new als runs score?"""
import json
from pathlib import Path
for p in sorted(Path("dist/data_value/runs").glob("als-*/*/*/*/**/training_complete.json")):
    d = json.loads(p.read_text())
    tags = d.get("tags") or d.get("language_tags") or {}
    print("%-58s tags=%s" % (str(p.parent).split("/runs/")[-1][:58], tags))
print("--- scores")
for p in sorted(Path("dist/data_value/runs").glob("als-*/**/scores.json")):
    d = json.loads(p.read_text())
    print("  %-7s %-26s %-9s %-10s %s" % (f"{d.get('language')}-{d.get('pivot')}",
          d.get("arm"), d.get("model"), d.get("direction"),
          round(d["chrf2pp"], 2) if d.get("chrf2pp") is not None else None))
