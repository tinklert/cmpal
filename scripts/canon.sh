set -u; cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
run(){ local DATA=$1; local OUT=$2; local SRC=$3; mkdir -p $OUT
  for b in POP RepeatLast GRU4Rec Caser NARM STAMP SASRec BERT4Rec SRGNN BlackBoxSSM; do
    for s in 0 1 2; do [ -f $SRC/${b}_s${s}.json ] && cp $SRC/${b}_s${s}.json $OUT/; done; done
  for M in CMPAL_full CMPAL_addou CMPAL_nodecouple CMPAL_noexploit CMPAL_nognn CMPAL_globalT CMPAL_notemp CMPAL_novarw CMPAL_gru; do
    for S in 0 1 2 3 4; do
      $PY train.py --data $DATA --out $OUT/${M}_s${S}.json --model $M --seed $S --device cuda >> $OUT/run.log 2>&1
      echo "[done] $M s=$S" >> $OUT/run.log
    done
  done
  echo CANON_DONE_$OUT >> $OUT/run.log; }
run data_217930 results_canon_217930 results_217930
run data results_canon_211302 results
run data_50161 results_canon_50161 results_50161
echo CANON_ALL_DONE >> canon_all.log
