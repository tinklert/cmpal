#!/bin/bash
# Orchestrate full experiment suite on server (run inside cmpal_run/).
set -u
PY=/root/miniconda3/envs/vertaxis/bin/python
DATA=/root/autodl-tmp/cmpal_run/data
RES=/root/autodl-tmp/cmpal_run/results
mkdir -p "$RES"
SEEDS="0 1 2"
EPOCHS=${EPOCHS:-30}

# main table: 10 baselines + our full model
MAIN="POP RepeatLast GRU4Rec Caser NARM STAMP SASRec BERT4Rec SRGNN BlackBoxSSM CMPAL_full"
# ablations of full model
ABL="CMPAL_nodecouple CMPAL_noexploit CMPAL_nognn CMPAL_globalT CMPAL_staticT CMPAL_notemp CMPAL_novarw CMPAL_gru"

run() {
  local model=$1 seed=$2
  local out="$RES/${model}_s${seed}.json"
  if [ -f "$out" ]; then echo "skip $out"; return; fi
  echo "=== RUN $model seed=$seed ==="
  $PY train.py --data "$DATA" --out "$out" --model "$model" --seed "$seed" --epochs "$EPOCHS" 2>&1
}

for m in $MAIN; do
  for s in $SEEDS; do run "$m" "$s"; done
done
for m in $ABL; do
  for s in $SEEDS; do run "$m" "$s"; done
done
echo "ALL DONE"
