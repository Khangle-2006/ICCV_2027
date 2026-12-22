#!/bin/bash
# dec2_chain.sh S PID : once the GPU run of decoder seed 0 (PID) has ended, score decoder seed 2 on every test set on the GPU, once (frozen code,
# same command as seed 0), then its development tests and the decision rules on its masks (as for seed 0)
S=$1; L=<LIGH_BIG>/log; cd <HOME>
while kill -0 $2 2>/dev/null; do sleep 30; done; bash $S/r5/exp/room.sh 14 3; date "+%F %T decoder seed 2: test sets"
CAP=256 FRAC=.22 python3 -I -B $S/r5/code/seal.py $S dec dec_s2 dec_s2 gpu:64-67 spelke fbms motion davis345 pin cocopan sbd grabcut berkeley 2>&1 | grep -v -i "warn\|hugg\|linalg" | cut -c1-400
for d in spelke_dev coco_dev davis_train; do bash $S/r5/exp/room.sh 12 3; CAP=256 FRAC=.2 $S/r4/gpy 64-67 $S/r5/code/dec_dev.py $S dec_s2 $d 2>&1 | grep -v -i "warn\|hugg\|linalg" | tail -2 | cut -c1-600 >> $L/decdev_s2_$d.txt; tail -1 $L/decdev_s2_$d.txt; done
for m in all first; do for d in spelke_dev coco_dev davis_train; do
  MASKS=$m CAP=256 FRAC=.15 $S/r4/gpy 64-67 $S/r5/code/dec_ask.py $S dec_s2 $d 400 2>&1 | grep -v -i "warn\|hugg\|linalg" | tail -1 | cut -c1-900 >> $L/decask_s2.txt
done; done; tail -6 $L/decask_s2.txt; date "+%F %T decoder seed 2 done"
