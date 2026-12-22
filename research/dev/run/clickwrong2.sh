#!/bin/bash
# the two sets that ran out of GPU memory, one after the other, once the DAVIS run (PID given) has ended
S=$1; P=$2; cd <HOME>; while [ -d /proc/$P ]; do sleep 5; done
for d in spelke_dev coco_dev; do
  TOKEN=1 CAP=256 FRAC=.22 CPU=3 $S/r4/gpy 26-28 $S/r5/code/clickwrong.py $S R_full_s0 final_s0 $d 300 10 now,side,far,last,side:.3 2>&1 | grep -v -i "warn\|hugg" | tail -6 | cut -c1-400 > $S/r5/exp/clickwrong_$d.txt; date "+%H:%M $d done"
done
cat $S/r5/exp/clickwrong_*.txt
