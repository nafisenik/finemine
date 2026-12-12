set -e
cd /mnt/nikeghbal/gga
python3 -c 'import ast,pathlib
for f in ("scripts/data_value_experiment.py","scripts/best_recipe.py"):
    ast.parse(pathlib.Path(f).read_text())
print("parse OK")'
python3 scripts/data_value_experiment.py --help > /dev/null && echo "argparse OK"
python3 scripts/data_value_experiment.py train --help 2>&1 | grep -c 'lora-learning-rate'
bash -n scripts/hcc_arms.sh && echo "bash OK"
python3 -c 'import sys; sys.path.insert(0,"scripts")
import argparse
from data_value_experiment import variant_suffix
def a(**kw):
    b=dict(unit="sentence",label_smoothing=0.0,dropout=None,select_on="loss",patience=0,
           epochs=3,learning_rate=3e-5,lora_learning_rate=2e-4,warmup_steps=0,max_steps=0,
           length_penalty=1.0); b.update(kw); return argparse.Namespace(**b)
print("lora 1e-4 ->", variant_suffix(a(lora_learning_rate=1e-4), decoding=False))
print("default   ->", repr(variant_suffix(a(), decoding=False)))'
