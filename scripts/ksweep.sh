#!/bin/bash
# 217930 K-sweep: test 命题1 identifiability boundary.
# p50=2 => decoupling unidentifiable at K=4; reduce K to match window |W|>=K+1.
set -u
cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
OUT=results_ksweep
mkdir -p $OUT
DATA=data_217930
for K in 1 2; do
  for M in CMPAL_full CMPAL_nodecouple; do
    for S in 0 1 2; do
      $PY train.py --data $DATA --out $OUT/${M}_K${K}_s${S}.json --model $M --seed $S --K $K --device cuda \
        >> $OUT/ksweep.log 2>&1
      echo "[done] $M K=$K s=$S" >> $OUT/ksweep.log
    done
  done
done
echo "KSWEEP_DONE" >> $OUT/ksweep.log
