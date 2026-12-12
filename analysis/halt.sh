cd /mnt/nikeghbal/gga
# The third job I added (rank64) exhausted the container's thread budget, which made every
# block-12 run die instantly with "libgomp: Thread creation failed". Stop it and the ladder,
# leave the main stream alone, then report what is left.
pkill -f "rank64[.]sh" 2>/dev/null
pkill -f "data_value_experiment.py train --language glk --pivot en --arm ours --model llm_lora" 2>/dev/null
bash scripts/stopstream.sh "21 12"
sleep 3
echo "--- remaining python jobs:"
ps -eo pid,etime,args | grep -a "[d]ata_value_experiment.py" | cut -c1-120
echo "--- limits:"
ulimit -u
nproc
