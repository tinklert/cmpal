PY=/root/miniconda3/envs/vertaxis/bin/python
DATA=/root/autodl-tmp/cmpal_run/data_50161; RES=/root/autodl-tmp/cmpal_run/results_50161
MODELS="SASRec BERT4Rec SRGNN BlackBoxSSM CMPAL_full CMPAL_nodecouple CMPAL_noexploit CMPAL_nognn CMPAL_globalT CMPAL_staticT CMPAL_notemp CMPAL_novarw CMPAL_gru"
for M in $MODELS; do for S in 0 1 2; do
  OUT="$RES/${M}_s${S}.json"
  if [ -f "$OUT" ]; then echo "skip $M s$S"; continue; fi
  echo ">>> $M s$S $(date +%H:%M:%S)"
  $PY train.py --data "$DATA" --out "$OUT" --model "$M" --seed "$S" --epochs 25 --lam_ou 1e-4
done; done
echo "S50161_DONE"