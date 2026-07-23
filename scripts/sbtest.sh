PY=/root/miniconda3/envs/vertaxis/bin/python
cd /root/autodl-tmp/cmpal_run
for SB in 1.5 3.0; do for S in 0 1 2; do
  $PY train.py --data data_217930 --out /tmp/sb_${SB}_${S}.json --model CMPAL_full --seed $S --epochs 30 --lam_ou 1e-4 --shrink_bias $SB 2>&1 | grep "seed$S] TEST" | sed "s/{.*NDCG@10.: \([0-9.]*\).*/sb= NDCG10=\1/"
done; done
echo SB_DONE