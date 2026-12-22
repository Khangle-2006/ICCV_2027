#!/bin/bash
# dec1_chain.sh S PID PID2 : once decoder seed 1 is trained (PID: the training script) and the GPU run of seed 2 (PID2) is over: every test set once (frozen code, same command), development tests,
# the decision rules on its masks, and the decoder as a judge of other systems' masks with all three seeds (main sets, then the appendix sets for all seeds)
S=$1; L=<LIGH_BIG>/log; O=<LIGH_BIG>/out; cd <HOME>
while kill -0 $2 2>/dev/null; do sleep 30; done; [ -f $O/dec_s1.pt ] || { date "+%F %T no model of seed 1"; exit 1; }
bash $S/r5/exp/room.sh 14 3; date "+%F %T decoder seed 1: test sets"
CAP=256 FRAC=.22 python3 -I -B $S/r5/code/seal.py $S dec dec_s1 dec_s1 gpu:56-59 spelke fbms motion davis345 pin cocopan sbd grabcut berkeley 2>&1 | grep -v -i "warn\|hugg\|linalg" | cut -c1-400
for d in spelke_dev coco_dev davis_train; do bash $S/r5/exp/room.sh 12 3; CAP=256 FRAC=.2 $S/r4/gpy 56-59 $S/r5/code/dec_dev.py $S dec_s1 $d 2>&1 | grep -v -i "warn\|hugg\|linalg" | tail -2 | cut -c1-600 >> $L/decdev_s1_$d.txt; tail -1 $L/decdev_s1_$d.txt; done
for m in all first; do for d in spelke_dev coco_dev davis_train; do
  MASKS=$m CAP=256 FRAC=.15 $S/r4/gpy 56-59 $S/r5/code/dec_ask.py $S dec_s1 $d 400 2>&1 | grep -v -i "warn\|hugg\|linalg" | tail -1 | cut -c1-900 >> $L/decask_s1.txt
done; done; tail -6 $L/decask_s1.txt
while kill -0 $3 2>/dev/null; do sleep 30; done
bash $S/r5/exp/decpick.sh $S "1" "fbms_test davis345 spelke_all motion_test" 56-59 "62 35 27 24" "0 1 2"
bash $S/r5/exp/decpick.sh $S "0 1 2" "cocopan pin_val grabcut berkeley sbd" 56-59 "62 35 27 24" "0 1 2"
date "+%F %T decoder seed 1 done"
