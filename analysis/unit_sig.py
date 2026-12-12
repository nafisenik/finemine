"""Paired bootstrap between training units of the same arm.

The report stage compares each arm against its designated rival, which is right for a data
claim but leaves unit-against-unit with no p-value. A +0.24 chrF++ gap on 2,996 sentences is
exactly the size that needs one.

Uses the experiment's own paired_test rather than a second copy of the bootstrap: the first
attempt at reimplementing it got the sacrebleu API wrong twice, and two implementations of
one statistic is how a reported p-value stops matching the code that produced it.
"""
import glob, importlib.util, json, pathlib, sys

spec = importlib.util.spec_from_file_location("dve", "scripts/data_value_experiment.py")
dve = importlib.util.module_from_spec(spec)
sys.modules["dve"] = dve
spec.loader.exec_module(dve)

def load(path):
    hits = glob.glob(path)
    if len(hits) != 1:
        return None
    return [json.loads(line) for line in
            pathlib.Path(hits[0]).read_text(encoding="utf-8").splitlines() if line.strip()]

for language, arm in (("glk", "ours"), ("bar", "ours"), ("glk", "human"),
                      ("bar", "lin_blind"), ("bar", "paired_ours")):
    base = f"dist/data_value/runs/{language}-en/{arm}/nllb600m/to_pivot"
    sentence = load(f"{base}/predictions.jsonl")
    if not sentence:
        continue
    header = False
    for unit in ("paragraph", "document", "mixed", "multi"):
        other = load(f"{base}/unit_{unit}/predictions.jsonl")
        if not other:
            continue
        if not header:
            print(f"\n{language}-en/{arm}   sentence baseline, n={len(sentence)}")
            header = True
        if len(other) != len(sentence):
            print(f"  {unit:10s} {len(other)} vs {len(sentence)} rows, not comparable")
            continue
        references = [row["reference"] for row in sentence]
        if references != [row["reference"] for row in other]:
            print(f"  {unit:10s} references differ; refusing to compare")
            continue
        result = dve.paired_test([row["hypothesis"] for row in sentence],
                                 [row["hypothesis"] for row in other],
                                 references, samples=1000)
        # sacrebleu keys its results by its own metric names, not by the keys handed to
        # PairedTest, so "chrf2pp" comes back as "chrF2++". stage_report works around the
        # same thing.
        for metric in ("chrF2++", "BLEU"):
            entry = result.get(metric)
            if entry is None:
                print(f"  {unit:10s} {metric}: absent, got {sorted(result)}")
                continue
            p = entry["p_value"]
            mark = "*" if p is not None and p < 0.05 else " "
            print(f"  {unit:10s} {metric:8s} {entry['baseline']:6.2f} -> "
                  f"{entry['system']:6.2f}  delta {entry['delta']:+6.2f}  "
                  f"p={'n/a' if p is None else format(p, '.3f')}{mark}")
