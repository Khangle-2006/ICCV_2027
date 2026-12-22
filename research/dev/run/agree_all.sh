#!/bin/bash
# release against engine on 48 DAVIS frames, 6 processes
S=<WORK>; C=$1; shift; i=0; N=$#
for c in "$@"; do taskset -c $c env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $S/gvenv/bin/python -I -B $S/r5/exp/agree9.py $C $i $N 2>&1 | grep -v -i "warn\|hugg" | tail -3 & i=$((i+1)); done; wait
