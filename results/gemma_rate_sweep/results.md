# gemma_lora learning-rate sweep (block 26)

8 scored run(s) for model `gemma_lora`.

| pair | arm | lr | chrF++ | chrF | TER | eff. batch | grouped | min |
|---|---|---|---|---|---|---|---|---|
| glk-en | human | 1e-05 | 20.84 | 22.29 | 102.92 | 32 | yes | 79 |
| glk-en | human | 3e-05 | 22.19 | 23.60 | 109.97 | 32 | yes | 71 |
| glk-en | human | 0.0001 | 22.56 | 24.09 | 142.70 | 32 | yes | 66 |
| glk-en | human | 0.0003 | 21.84 | 23.30 | 120.21 | 32 | yes | 51 |
| glk-en | ours | 1e-05 | 19.23 | 20.95 | 118.98 | 32 | yes | 65 |
| glk-en | ours | 3e-05 | 20.68 | 22.45 | 97.21 | 32 | yes | 75 |
| glk-en | ours | 0.0001 | 21.13 | 23.07 | 100.18 | 32 | yes | 74 |
| glk-en | ours | 0.0003 | 20.07 | 21.78 | 100.64 | 32 | yes | 59 |

Best chrF++ overall: **22.56** at lr 0.0001 on glk-en/human.

- `human`: best lr 0.0001 (22.56 chrF++ over 4 rung(s))
- `ours`: best lr 0.0001 (21.13 chrF++ over 4 rung(s))
