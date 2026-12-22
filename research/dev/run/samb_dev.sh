#!/bin/bash
# masks of SAM ViT-B on the development sets (for the cheap rival and the combined rule), then their value under our belief, seed 0
S=$1; cd <HOME>; export CAP=256 RES=$S/r5/exp/prop FRAC=.2
for d in spelke_dev:100000 davis_train:400 coco_dev:400; do st=${d%:*}; mv -n $RES/prop_${st}_sam_b_p0.npz $S/r5/exp/prop_${st}_sam_b_smoke.npz 2>/dev/null
  MAX=${d#*:} $S/r4/gpy 28-31 $S/r5/code/prop2.py $S sam_b $st > $RES/log_prop_${st}_sam_b.txt 2>&1 || echo "FAILED $st"; grep -v -i "warn\|hugg" $RES/log_prop_${st}_sam_b.txt | tail -1 | cut -c1-300
  OPENBLAS_NUM_THREADS=1 THREADS=2 taskset -c 28,29 $S/gvenv/bin/python -I -B $S/r5/code/pick9.py $RES final_s0 $st sam_b 2>&1 | tail -1; done; date +%H:%M
