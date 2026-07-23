PY=/root/miniconda3/envs/vertaxis/bin/python
DATA=/root/autodl-tmp/cmpal_run/data
RES=/root/autodl-tmp/cmpal_run/results
# all 9 variants x3 seeds
for M in CMPAL_full CMPAL_nodecouple CMPAL_noexploit CMPAL_nognn CMPAL_globalT CMPAL_staticT CMPAL_notemp CMPAL_novarw CMPAL_gru; do
  for S in 0 1 2; do
    $PY train.py --data "$DATA" --out "$RES/${M}_s${S}.json" --model "$M" --seed "$S" --epochs 30 --lam_ou 1e-4 2>&1 | grep -E "seed$S\] TEST"
  done
done
# extra seeds for close variants -> 5 seeds
for M in CMPAL_full CMPAL_globalT CMPAL_staticT CMPAL_novarw; do
  for S in 3 4; do
    $PY train.py --data "$DATA" --out "$RES/${M}_s${S}.json" --model "$M" --seed "$S" --epochs 30 --lam_ou 1e-4 2>&1 | grep -E "seed$S\] TEST"
  done
done
echo "RERUN_DONE"
