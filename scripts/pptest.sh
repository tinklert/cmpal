PY=/root/miniconda3/envs/vertaxis/bin/python
cd /root/autodl-tmp/cmpal_run
for S in 0 1 2; do
  $PY train.py --data data_217930 --out /tmp/pp_${S}.json --model CMPAL_full --seed $S --epochs 30 --lam_ou 1e-4 2>&1 | grep "seed$S] TEST" | sed "s/{.*NDCG@10.: \([0-9.]*\).*MRR.: \([0-9.]*\).*/NDCG10=\1 MRR=\2/"
done
echo PP_DONE