set -u; cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
OUT=results_nlltest_217930; mkdir -p $OUT
for M in CMPAL_full CMPAL_globalT CMPAL_staticT CMPAL_novarw CMPAL_nognn CMPAL_nodecouple CMPAL_notemp CMPAL_noexploit; do
  for S in 0 1 2; do
    $PY train.py --data data_217930 --out $OUT/${M}_s${S}.json --model $M --seed $S --device cuda >> $OUT/run.log 2>&1
    echo "[done] $M s=$S" >> $OUT/run.log
  done
done
echo NLLTEST_DONE >> $OUT/run.log
