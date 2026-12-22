#!/bin/bash
# the three systems choose among SAM's masks, development sets
S=$1; cd <HOME>; export CAP=256 FRAC=.15 BS=6 RES=$S/r5/exp/sam; R=fx_s0@0.1653,0.055,0.3329,0.0183,0.4966,0.1108,0.2466,0.4066,0.0821,0.0369
for d in davis_train:400 spelke_dev:100000 coco_dev:400; do for k in "ours R_full_s0+final_s0 final_s0" "rule $R rule" "dec dec_s0 dec_s0"; do set -- $k
  MAX=${d#*:} TAG=$3 $S/r5/exp/gq.sh 3000 $S/r4/gpy 22-25 $S/r5/code/sampick.py $S $1 $2 ${d%:*} 2>&1 | grep -v -i "warn\|hugg" | tail -1 | cut -c1-900; done; done
