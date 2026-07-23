#!/bin/bash
cd /root/autodl-tmp/cmpal_run
pkill -9 -f phase3.sh; pkill -9 -f phase2b; pkill -9 -f "bash phase2.sh"; pkill -9 -f sens_driver; pkill -9 -f robust_driver; pkill -9 -f econ_eval; pkill -9 -f interp_extract; pkill -9 -f train.py
sleep 10
pkill -9 -f train.py; sleep 2
rm -f results_sens/*.json results_sens/sens.log phase3.lock phase2b.lock
nohup bash phase3.sh >phase3_outer.log 2>&1 &
echo "RESTART_DONE pid=$! $(date)" >restart_done.txt
