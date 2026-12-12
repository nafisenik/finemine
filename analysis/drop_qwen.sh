#!/bin/bash
# Delete every llm_lora run. They trained with --max-steps ignored and no early stopping, so
# each ran the full 12 epochs -- about 39,000 updates on a six-figure arm against the 3,000
# the protocol specifies -- and ended on the last update rather than the best dev loss.
# They are not the experiment the code now describes, at roughly 13x the budget.
set -u
cd "$(dirname "$0")/.."
before=$(find dist/data_value/runs -name scores.json | wc -l | tr -d ' ')
found=$(find dist/data_value/runs -type d -name llm_lora | wc -l | tr -d ' ')
scored=$(find dist/data_value/runs -path "*/llm_lora/*" -name scores.json | wc -l | tr -d ' ')
find dist/data_value/runs -type d -name llm_lora -print -exec rm -rf {} + 2>/dev/null | sed 's/^/  removing /'
after=$(find dist/data_value/runs -name scores.json | wc -l | tr -d ' ')
echo "llm_lora directories: $found, scored runs inside: $scored"
echo "scored runs on disk: $before -> $after"
