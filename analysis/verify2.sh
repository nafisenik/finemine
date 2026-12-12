set -e
cd /mnt/nikeghbal/gga
python3 scripts/data_value_experiment.py train --help 2>&1 | grep -E 'lora-rank|lora-learning-rate'
python3 -c 'import sys,argparse; sys.path.insert(0,"scripts")
from data_value_experiment import variant_suffix
def a(**kw):
    b=dict(unit="sentence",label_smoothing=0.0,dropout=None,select_on="chrf",patience=5,
           epochs=12,learning_rate=3e-5,lora_learning_rate=2e-4,lora_rank=16,
           warmup_steps=0,max_steps=0,length_penalty=1.0); b.update(kw)
    return argparse.Namespace(**b)
print("lora lr3e-4 r64 ->", variant_suffix(a(lora_learning_rate=3e-4,lora_rank=64), decoding=False))
print("marian do0.3    ->", variant_suffix(a(dropout=0.3), decoding=False))'
bash -n scripts/hcc_arms.sh && echo "bash OK"
