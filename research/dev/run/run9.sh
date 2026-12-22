#!/bin/bash
# usage: run9.sh CPUS SEED NAME args...   one stage-2 belief run with the settings of the released model
S=<WORK>; c=$1; s=$2; n=$3; shift 3
$S/r4/gpy $c $S/r5/code/fuse9.py $S r3_order_s$s $n --zset 1,1.5,2,3 --steps 1000 --evals 1 --bal 1 --tr $s --seed $s "$@" > $S/r5/log_$n\_s$s.txt 2>&1
