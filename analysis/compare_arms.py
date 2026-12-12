import json, re, statistics, unicodedata

ARMS = ("ours_matched_gga", "gga_blind", "gga_variant_a", "gga_variant_b", "ours")

def load(arm):
    path = f"dist/data_value/arms/bar-en/{arm}/train.jsonl"
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]

def key(text):
    return re.sub(r"\W+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()

header = ("arm", "pairs", "bar_chars", "en_chars", "ratio", "uniq_bar", "docs")
print("%-18s %8s %10s %9s %6s %9s %7s" % header)
index = {}
for name in ARMS:
    rows = load(name)
    low = [len(r["low"]) for r in rows]
    piv = [len(r["pivot"]) for r in rows]
    mlow, mpiv = statistics.median(low), statistics.median(piv)
    index[name] = {key(r["low"]): r for r in rows}
    docs = {r.get("document_id") for r in rows}
    print("%-18s %8d %10.0f %9.0f %6.2f %9d %7d"
          % (name, len(rows), mlow, mpiv, mpiv / max(mlow, 1), len(index[name]), len(docs)))

print()
for other in ("gga_blind", "gga_variant_a", "gga_variant_b"):
    shared = set(index["ours"]) & set(index[other])
    print("ours (full, %d) vs %-14s %6d identical Bavarian sources"
          % (len(index["ours"]), other + ":", len(shared)))

# Where sources coincide, the same Bavarian sentence carries two English translations --
# hers and ours. That isolates the translator from every other difference.
shared = sorted(set(index["ours"]) & set(index["gga_blind"]))
if shared:
    print("\nsame source, two translations (first 4 of %d):" % len(shared))
    for k in shared[:4]:
        print("  bar : %s" % index["ours"][k]["low"][:110])
        print("  ours: %s" % index["ours"][k]["pivot"][:110])
        print("  hers: %s" % index["gga_blind"][k]["pivot"][:110])
        print()
    ours_len = statistics.median(len(index["ours"][k]["pivot"]) for k in shared)
    hers_len = statistics.median(len(index["gga_blind"][k]["pivot"]) for k in shared)
    identical = sum(1 for k in shared
                    if key(index["ours"][k]["pivot"]) == key(index["gga_blind"][k]["pivot"]))
    print("on the shared sources: median en length ours %.0f vs hers %.0f; "
          "identical translations %d/%d" % (ours_len, hers_len, identical, len(shared)))
