cd /root/autodl-tmp/cmpal_run; PY=/root/miniconda3/envs/vertaxis/bin/python
for M in CMPAL_tcn CMPAL_fixedT CMPAL_mlp CMPAL_expfixed CMPAL_explast; do
  $PY train.py --data data --out /tmp/smoke_${M}.json --model $M --seed 0 --epochs 1 --bs 1024 --device cuda >/tmp/smoke_${M}.log 2>&1
  echo "[$M] exit=$? $($PY -c "import json;print('NDCG10=',round(json.load(open('/tmp/smoke_${M}.json'))['test']['NDCG@10'],4))" 2>/dev/null || tail -3 /tmp/smoke_${M}.log)" >> /tmp/smoke_summary.txt
done
echo SMOKE_DONE >> /tmp/smoke_summary.txt
