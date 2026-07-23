PY=/root/miniconda3/envs/vertaxis/bin/python
DATA=/root/autodl-tmp/cmpal_run/data; RES=/root/autodl-tmp/cmpal_run/results
for M in CMPAL_full CMPAL_globalT CMPAL_staticT CMPAL_novarw; do
  for S in 5 6 7; do
    $PY train.py --data "$DATA" --out "$RES/${M}_s${S}.json" --model "$M" --seed "$S" --epochs 30 --lam_ou 1e-4 2>&1 | grep -E "seed$S\] TEST"
  done
done
echo "EXTRA_DONE"
