set -u; cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
OUT=results_sens; mkdir -p $OUT; DATA=data; LOG=$OUT/sens.log
# Sensitivity uses a FIXED training budget + a fixed 150k-row train subsample across the whole grid:
# bounds wall-clock and makes cells directly comparable at equal compute/data (standard for response-surface sweeps).
BUD="--epochs 14 --patience 3 --bs 4096 --subsample 150000"
run(){ local f=$1; shift; [ -f $OUT/$f ] && { echo "skip $f" >>$LOG; return; }
  $PY train.py --data $DATA --out $OUT/$f --model "$@" $BUD --seed 0 --device cuda >>$LOG 2>&1; echo "[done] $f" >>$LOG; }

# ---- H1: lr x dropout (8x8=64), CMPAL_full ----
LRS=(0.0003 0.0005 0.0007 0.001 0.0015 0.002 0.003 0.005)
DOS=(0.0 0.05 0.1 0.15 0.2 0.3 0.4 0.5)
for lr in "${LRS[@]}"; do for do in "${DOS[@]}"; do
  run "H1_lr${lr}_do${do}.json" CMPAL_full --lr $lr --dropout $do
done; done
echo "H1_DONE" >>$LOG

# ---- H2: lam_phi x lam_ou (8x8=64), CMPAL_addou (ou on so lam_ou active) ----
LPS=(0.0 0.00001 0.00003 0.0001 0.0003 0.001 0.003 0.01)
LOS=(0.0 0.0001 0.0003 0.001 0.003 0.01 0.03 0.1)
for lp in "${LPS[@]}"; do for lo in "${LOS[@]}"; do
  run "H2_lp${lp}_lo${lo}.json" CMPAL_addou --lam_phi $lp --lam_ou $lo
done; done
echo "H2_DONE" >>$LOG

# ---- H3: K x lr (4x15=60), CMPAL_full, d=96 ----
KS=(3 4 6 8)
KLRS=(0.0002 0.0003 0.0004 0.0005 0.0007 0.0009 0.001 0.0012 0.0015 0.002 0.0025 0.003 0.004 0.005 0.007)
for k in "${KS[@]}"; do for lr in "${KLRS[@]}"; do
  run "H3_K${k}_lr${lr}.json" CMPAL_full --K $k --d 96 --lr $lr
done; done
echo "H3_DONE" >>$LOG
echo "SENS_ALL_DONE" >>$LOG
