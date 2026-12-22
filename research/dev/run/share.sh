#!/bin/bash
# share.sh CPUS MODEL   : clicks on the development sets with one trained reader (looks judged by the reader alone), 120 objects per set, 5 clicks
S=<WORK>; cd <HOME>; export CAP=256 FRAC=.25 RES=$S/r5/exp/share TAG=$2 BS=12; mkdir -p $RES
for d in spelke_dev coco_dev davis_train; do $S/r4/gpy $1 $S/r5/code/noc.py $S $2 none $d 5 120 2>&1 | grep -v -i "warn\|hugg" | tail -1; done
