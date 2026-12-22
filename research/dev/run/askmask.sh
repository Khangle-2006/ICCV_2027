#!/bin/bash
# askmask.sh S DIRS TAG SET MODEL FIRST COUNT "CORES" : questions on another system's masks, one process per core
S=$1; C=$8; n=$(echo $C | wc -w); cd <HOME>; i=0; L=${2%%,*}
for c in $(echo $C); do taskset -c $c env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $S/gvenv/bin/python -I -B $S/r5/code/askmask.py $S $2 $3 $4 $5 $6 $7 $i $n > $L/log_askmask_$4_$5$6_$3_p$i.txt 2>&1 & i=$((i+1)); done; wait; grep -l Traceback $L/log_askmask_$4_$5$6_$3_p*.txt
