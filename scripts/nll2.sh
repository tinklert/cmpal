set -u; cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
run(){ local DATA=$1; local OUT=$2; mkdir -p $OUT
  for M in CMPAL_full CMPAL_globalT CMPAL_staticT CMPAL_novarw CMPAL_nognn CMPAL_nodecouple CMPAL_notemp CMPAL_noexploit CMPAL_gru; do
    for S in 0 1 2; do
      $PY train.py --data $DATA --out $OUT/${M}_s${S}.json --model $M --seed $S --device cuda >> $OUT/run.log 2>&1
      echo "[done] $M s=$S" >> $OUT/run.log
    done
  done
  echo NLL2_DONE_$OUT >> $OUT/run.log; }
run data results_nlltest_211302
run data_50161 results_nlltest_50161
echo NLL2_ALL_DONE >> nll2_all.log
