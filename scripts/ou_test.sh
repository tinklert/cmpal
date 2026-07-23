PY=/root/miniconda3/envs/vertaxis/bin/python
for LO in 0.005 0.01 0.02 0.05; do for S in 0 1 2; do
  $PY train.py --data data --out /tmp/ou_${LO}_${S}.json --model CMPAL_full --seed $S --epochs 30 --lam_ou $LO 2>&1 | grep "seed$S] TEST" | sed "s/{.*NDCG@10.: \([0-9.]*\).*MRR.: \([0-9.]*\).*/lam= NDCG10=\1 MRR=\2/"
done; done
echo OU_TEST_DONE
