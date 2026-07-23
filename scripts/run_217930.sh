PY=/root/miniconda3/envs/vertaxis/bin/python
DATA=/root/autodl-tmp/cmpal_run/data_217930; RES=/root/autodl-tmp/cmpal_run/results_217930
MODELS="POP RepeatLast GRU4Rec Caser NARM STAMP SASRec BERT4Rec SRGNN BlackBoxSSM CMPAL_full CMPAL_nodecouple CMPAL_noexploit CMPAL_nognn CMPAL_globalT CMPAL_staticT CMPAL_notemp CMPAL_novarw CMPAL_gru"
for M in $MODELS; do for S in 0 1 2; do
  $PY train.py --data "$DATA" --out "$RES/${M}_s${S}.json" --model "$M" --seed "$S" --epochs 30 --lam_ou 1e-4 2>&1 | grep -E "seed$S\] TEST"
done; done
echo "S217930_DONE"
