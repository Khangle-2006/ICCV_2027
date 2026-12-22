#!/bin/bash
# SAM ViT-B on the development sets: embeddings on the GPU, then both ways of choosing the first answer, in parallel on the processor
S=$1; cd <HOME>; E="OPENBLAS_NUM_THREADS=1"; export RES=$S/r5/exp/sam
FRAC=.2 $S/r4/gpy 18-21 $S/r5/code/sam_feat.py $S spelke_dev coco_dev@400 davis_train@400 2>&1 | grep -v -i "warn\|hugg" | tail -4 | cut -c1-300
c=14; for d in spelke_dev:100000 coco_dev:400 davis_train:400; do for w in max single; do
  (MAX=${d#*:} SAM_FIRST=$w TAG=sam_$w taskset -c $((c)),$((c+1)) env $E $S/gvenv/bin/python -I -B $S/r5/code/oncpu.py 2 $S/r5/code/sam_one.py $S ${d%:*} 2>&1 | grep -v -i "warn\|hugg" | tail -1 | cut -c1-300) & c=$((c+2)); done; done; wait
