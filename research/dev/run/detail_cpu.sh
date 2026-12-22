#!/bin/bash
# the same as detail.sh on the CPU: twelve runs, at most N at a time, 2 threads each, free cores only
S=<WORK>; cd <HOME>; export RES=$S/r5/exp/detail M=1 MAX=$3 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2; mkdir -p $RES; R=$1; T=$2; shift 3; C=("$@"); i=0
for c in 128 168 256 0; do for d in spelke_dev coco_dev davis_train; do
 k=${C[$((i % ${#C[@]}))]}; (CAP=$c TAG=cap$c taskset -c $k $S/gvenv/bin/python -I -B $S/r5/code/oncpu.py 2 $S/r5/code/detail1.py $S $R $T $d 2>&1 | grep -v -i "warn\|hugg" | tail -1 | cut -c1-200) & i=$((i+1)); [ $((i % ${#C[@]})) -eq 0 ] && wait; done; done; wait
