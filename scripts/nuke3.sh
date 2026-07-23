#!/bin/bash
cd /root/autodl-tmp/cmpal_run
for k in $(seq 1 12); do
  pkill -9 -f train.py; pkill -9 -f sens_driver; pkill -9 -f robust_driver; pkill -9 -f econ_eval; pkill -9 -f interp_extract; pkill -9 -f phase3.sh; pkill -9 -f phase2b; pkill -9 -f "bash phase2.sh"
  sleep 3
done
rm -f results_sens/*.json results_sens/sens.log phase3.lock phase2b.lock
echo "NUKE3_DONE $(date)" > nuke3_done.txt
