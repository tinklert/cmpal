#!/bin/bash
# ARD sweep on 217930: find (lam_ard,lam_gate) where full >= all decoupled variants.
set -u
cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
DATA=data_217930
run_set () {
  local OUT=$1; local LA=$2; local LG=$3
  mkdir -p $OUT
  for M in CMPAL_full CMPAL_globalT CMPAL_staticT CMPAL_novarw CMPAL_nognn CMPAL_noexploit CMPAL_gru; do
    for S in 0 1 2; do
      $PY train.py --data $DATA --out $OUT/${M}_s${S}.json --model $M --seed $S --device cuda \
        --lam_ard $LA --lam_gate $LG >> $OUT/run.log 2>&1
      echo "[done] $M s=$S" >> $OUT/run.log
    done
  done
  echo "ARD_DONE_${OUT}" >> $OUT/run.log
}
run_set results_217930_ard1 0.05 0.05
run_set results_217930_ard2 0.10 0.15
echo "ARD_SWEEP_ALL_DONE" >> ard_sweep_outer.log
