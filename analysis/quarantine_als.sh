#!/bin/bash
# Delete every Alemannic run: each was trained under NLLB's als_Latn tag, which is Tosk
# Albanian, not Alemannic, so none of them measures the experiment the code describes. They
# are removed rather than kept so that no stale number can reach a table -- arm() will
# retrain each one now that LANGUAGES["als"]["tag"] is gsw_Latn.
set -u
cd "$(dirname "$0")/.."
removed=0
for pair in als-en als-de; do
  [ -d "dist/data_value/runs/$pair" ] || continue
  n=$(find "dist/data_value/runs/$pair" -name scores.json | wc -l | tr -d ' ')
  rm -rf "dist/data_value/runs/$pair"
  echo "deleted $pair ($n scored runs)"
  removed=$((removed + n))
done
echo "removed $removed scored als runs"
find dist/data_value/runs -name scores.json | wc -l | sed 's/^/scored runs remaining: /'
