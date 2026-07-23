set -u; cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
run(){ local DATA=$1; local OUT=$2;
  # non-trainable baselines: seed-invariant -> copy s0 to s3,s4 for uniform n=5
  for b in POP RepeatLast; do for s in 3 4; do [ -f $OUT/${b}_s0.json ] && cp $OUT/${b}_s0.json $OUT/${b}_s${s}.json; done; done
  for b in GRU4Rec Caser NARM STAMP SASRec BERT4Rec SRGNN BlackBoxSSM; do
    for s in 3 4; do
      [ -f $OUT/${b}_s${s}.json ] && continue
      $PY train.py --data $DATA --out $OUT/${b}_s${s}.json --model $b --seed $s --device cuda >> $OUT/topup.log 2>&1
      echo "[topup done] $OUT $b s=$s" >> $OUT/topup.log
    done
  done
  echo "TOPUP_DONE $OUT" >> $OUT/topup.log; }
run data_217930 results_canon_217930
run data results_canon_211302
run data_50161 results_canon_50161
echo TOPUP_ALL_DONE >> /root/autodl-tmp/cmpal_run/topup_all.log
