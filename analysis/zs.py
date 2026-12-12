import json
d = json.load(open("dist/data_value/runs/glk-en/ours/zeroshot/to_pivot/scores.json"))
print({k: d.get(k) for k in ("model", "arm", "direction", "chrf2pp", "bleu", "ter", "base")})
