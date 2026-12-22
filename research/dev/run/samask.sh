#!/bin/bash
# samask.sh S SET MAX "CORES" : one process of one thread per core
S=$1; cd <HOME>; export RES=${RES:-$S/r5/exp/sam} MAX=$3; n=$(echo $4 | wc -w); i=0
for c in $4; do (taskset -c $c env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $S/gvenv/bin/python -I -B $S/r5/code/oncpu.py 1 $S/r5/code/samask.py $S $2 $i $n 2>&1 | grep -v -i "warn\|hugg" | tail -1 | cut -c1-900 > $RES/log_$2_$i.txt) & i=$((i+1)); done; wait
grep -L "first" $RES/log_$2_*.txt; echo "$2 done $(date +%H:%M:%S)"
