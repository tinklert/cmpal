#!/bin/bash
# Rerun all CMPAL variants with 命题1 window-gated decoupling. $1=dataset dir, $2=out dir.
set -u
cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
DATA=$1
OUT=$2
SRC=$3   # existing results dir to copy baseline jsons from
mkdir -p $OUT
# copy baselines (unchanged by the gated-decoupling edit)
for b in POP RepeatLast GRU4Rec Caser NARM STAMP SASRec BERT4Rec SRGNN BlackBoxSSM; do
  for s in 0 1 2; do
    [ -f $SRC/${b}_s${s}.json ] && cp $SRC/${b}_s${s}.json $OUT/${b}_s${s}.json
  done
done
for M in CMPAL_full CMPAL_nodecouple CMPAL_noexploit CMPAL_nognn CMPAL_globalT CMPAL_staticT CMPAL_notemp CMPAL_novarw CMPAL_gru; do
  for S in 0 1 2; do
    $PY train.py --data $DATA --out $OUT/${M}_s${S}.json --model $M --seed $S --device cuda >> $OUT/run.log 2>&1
    echo "[done] $M s=$S" >> $OUT/run.log
  done
done
echo "RERUN_DONE_${OUT}" >> $OUT/run.log
