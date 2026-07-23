set -u; cd /root/autodl-tmp/cmpal_run
PY=/root/miniconda3/envs/vertaxis/bin/python
ML=phase2_master.log; echo "PHASE2_START $(date)" >$ML

# 0) wait for baseline topup to finish (shares GPU) -- poll up to ~3h
for i in $(seq 1 360); do [ -f topup_all.log ] && break; sleep 30; done
echo "topup_all present=$([ -f topup_all.log ] && echo yes) $(date)" >>$ML

# 1) save CMPAL_full checkpoints (seed 0) for interpretability/economic analysis
[ -f ckpt_full_211302.pt ] || $PY train.py --data data       --out /tmp/full_ckpt_211302.json --model CMPAL_full --seed 0 --save_ckpt ckpt_full_211302.pt --device cuda >>$ML 2>&1
[ -f ckpt_full_217930.pt ] || $PY train.py --data data_217930 --out /tmp/full_ckpt_217930.json --model CMPAL_full --seed 0 --save_ckpt ckpt_full_217930.pt --device cuda >>$ML 2>&1
echo "CKPT_DONE $(date)" >>$ML

# 2) sensitivity heatmaps
bash sens_driver.sh >>$ML 2>&1
echo "SENS_STEP_DONE $(date)" >>$ML

# 3) robustness module replacement
bash robust_driver.sh >>$ML 2>&1
echo "ROBUST_STEP_DONE $(date)" >>$ML

# 4) economic-benefit analysis
$PY econ_eval.py --data data       --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_211302.jsonl --out econ_211302.json >>$ML 2>&1
$PY econ_eval.py --data data_217930 --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_217930.jsonl --out econ_217930.json >>$ML 2>&1
echo "ECON_DONE $(date)" >>$ML

# 5) interpretability extraction
$PY interp_extract.py --data data       --ckpt ckpt_full_211302.pt --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_211302.jsonl --out interp_211302.json --arr interp_arr_211302.npz --seller 211302 >>$ML 2>&1
$PY interp_extract.py --data data_217930 --ckpt ckpt_full_217930.pt --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_217930.jsonl --out interp_217930.json --arr interp_arr_217930.npz --seller 217930 >>$ML 2>&1
echo "INTERP_DONE $(date)" >>$ML

# 6) task-1 aggregation (std + lift)
$PY agg_final.py >>agg_final_out.txt 2>&1
echo "PHASE2_ALL_DONE $(date)" >>$ML
