cd /mnt/nikeghbal/gga
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
python3 scripts/data_value_experiment.py prepare --baselines-only \
  --languages glk bar mzn als frr 2>&1 | tail -70
