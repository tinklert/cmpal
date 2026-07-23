#!/bin/bash
set -u; cd /root/autodl-tmp/cmpal_run
# single-instance lock for the WHOLE run: a duplicate launch exits immediately
exec 9>phase3.lock
if ! flock -n 9; then echo "phase2b already running, exit" >>phase2_master.log; exit 0; fi
PY=/root/miniconda3/envs/vertaxis/bin/python
ML=phase2_master.log; echo "PHASE2B_START(locked) $(date)" >>$ML

# kill any orphaned trainings/drivers from earlier hand-killed runs (we hold the lock; no own children yet)
pkill -9 -f train.py 2>/dev/null; pkill -9 -f sens_driver.sh 2>/dev/null
pkill -9 -f robust_driver.sh 2>/dev/null; pkill -9 -f econ_eval.py 2>/dev/null; pkill -9 -f interp_extract.py 2>/dev/null
pkill -9 -f "bash phase2.sh"; pkill -9 -f phase2b 2>/dev/null
sleep 5
rm -f results_sens/*.json results_sens/sens.log 2>/dev/null

bash sens_driver.sh >>$ML 2>&1
$PY agg_sens.py >>$ML 2>&1
echo "SENS_STEP_DONE $(date)" >>$ML

bash robust_driver.sh >>$ML 2>&1
$PY agg_robust.py >>$ML 2>&1
echo "ROBUST_STEP_DONE $(date)" >>$ML

$PY econ_eval.py --data data       --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_211302.jsonl --out econ_211302.json >>$ML 2>&1
$PY econ_eval.py --data data_217930 --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_217930.jsonl --out econ_217930.json >>$ML 2>&1
echo "ECON_DONE $(date)" >>$ML

$PY interp_extract.py --data data       --ckpt ckpt_full_211302.pt --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_211302.jsonl --out interp_211302.json --arr interp_arr_211302.npz --seller 211302 >>$ML 2>&1
$PY interp_extract.py --data data_217930 --ckpt ckpt_full_217930.pt --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_217930.jsonl --out interp_217930.json --arr interp_arr_217930.npz --seller 217930 >>$ML 2>&1
echo "INTERP_DONE $(date)" >>$ML

$PY agg_final.py >>agg_final_out.txt 2>&1
echo "PHASE2_ALL_DONE $(date)" >>$ML
