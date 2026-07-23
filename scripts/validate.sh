cd /root/autodl-tmp/cmpal_run; PY=/root/miniconda3/envs/vertaxis/bin/python; V=/tmp/validate.txt; : >$V
echo "== econ price+POP ==" >>$V
$PY econ_eval.py --data data --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_211302.jsonl --out /tmp/econ_test.json --models POP,RepeatLast >>$V 2>&1
echo "exit=$?" >>$V
echo "== make 1-epoch ckpt ==" >>$V
$PY train.py --data data --out /tmp/ckpt_test_res.json --model CMPAL_full --seed 0 --epochs 1 --save_ckpt /tmp/ckpt_test.pt --device cuda >>$V 2>&1
echo "exit=$?" >>$V
echo "== interp on test ckpt ==" >>$V
$PY interp_extract.py --data data --ckpt /tmp/ckpt_test.pt --axis /root/autodl-tmp/ConvGenRec/data_v6/axis_labels_v3_211302.jsonl --out /tmp/interp_test.json --arr /tmp/interp_test.npz --seller 211302 >>$V 2>&1
echo "exit=$?" >>$V
echo VALIDATE_DONE >>$V
