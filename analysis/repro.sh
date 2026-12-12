cd /mnt/nikeghbal/gga
export CUDA_VISIBLE_DEVICES=1
python3 scripts/data_value_experiment.py train --language bar --pivot en --arm public_prose \
  --model marian --direction to_pivot --epochs 12 --learning-rate 0.0003 --patience 5 \
  --select-on chrf 2>&1 | tail -25
