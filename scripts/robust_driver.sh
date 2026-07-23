set -u; cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
# New module-replacement variants (canonical full/gru/globalT/noexploit reused from results_canon_*).
# Module1 encoder backbone: {transformer*, gru, lstm, tcn}
# Module2 choice/temperature head: {per-axis Gibbs*, globalT, fixedT, mlp}
# Module3 exploit channel: {gated*, noexploit, expfixed, explast}
NEW="CMPAL_lstm CMPAL_tcn CMPAL_fixedT CMPAL_mlp CMPAL_expfixed CMPAL_explast"
run(){ local DATA=$1; local OUT=$2; mkdir -p $OUT
  for M in $NEW; do for S in 0 1 2; do
    [ -f $OUT/${M}_s${S}.json ] && { echo "skip $OUT/${M}_s${S}" >>$OUT/robust.log; continue; }
    $PY train.py --data $DATA --out $OUT/${M}_s${S}.json --model $M --seed $S --device cuda >>$OUT/robust.log 2>&1
    echo "[done] $OUT $M s=$S" >>$OUT/robust.log
  done; done
  echo "ROBUST_DONE $OUT" >>$OUT/robust.log; }
run data results_robust_211302
run data_217930 results_robust_217930
echo ROBUST_ALL_DONE >> /root/autodl-tmp/cmpal_run/robust_all.log
