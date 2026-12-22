#!/bin/bash
# detail.sh CPUS READER STAGE2 N  : first answer on the development sets when the network sees images of different sharpness (longer side 128, 168, 256, all); N objects per set
S=<WORK>; cd <HOME>; export RES=$S/r5/exp/detail FRAC=.2 M=1 MAX=$4; mkdir -p $RES
for c in 128 168 256 0; do for d in spelke_dev coco_dev davis_train; do CAP=$c TAG=cap$c $S/r4/gpy $1 $S/r5/exp/detail1.py $S $2 $3 $d 2>&1 | grep -v -i "warn\|hugg" | tail -1 | cut -c1-200; done; done
