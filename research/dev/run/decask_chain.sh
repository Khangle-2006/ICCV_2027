#!/bin/bash
# the decision rules on the masks of the mask decoder: each seed as soon as its development tests are done
S=$1; L=<LIGH_BIG>/log; O=<LIGH_BIG>/out; cd <HOME>
for s in 0 1 2; do
  until [ -f $O/decdev_dec_s${s}_davis_train.npz ]; do sleep 30; done; sleep 20
  for m in all first; do for d in spelke_dev coco_dev davis_train; do
    MASKS=$m CAP=256 FRAC=.15 $S/r4/gpy 68-71 $S/r5/code/dec_ask.py $S dec_s$s $d 400 2>&1 | grep -v -i "warn\|hugg" | tail -1 | cut -c1-900 >> $L/decask_s$s.txt
  done; done; tail -6 $L/decask_s$s.txt; date "+%H:%M seed $s"
done
