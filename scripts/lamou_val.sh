PY=/root/miniconda3/envs/vertaxis/bin/python
for LO in 0 0.0002 0.0005 0.001 0.002 0.005; do for S in 0 1 2; do
  $PY train.py --data data --out /tmp/lv_${LO}_${S}.json --model CMPAL_full --seed $S --epochs 30 --lam_ou $LO >/dev/null 2>&1
  $PY -c "import json;o=json.load(open(\"/tmp/lv_${LO}_${S}.json\"));print(f\"lam=${LO} s${S} val={o.get(\"best_val_ndcg10\",0):.4f} test={o[\"test\"][\"NDCG@10\"]:.4f}\")"
done; done
echo LAMOU_VAL_DONE
