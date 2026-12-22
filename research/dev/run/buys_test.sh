#!/bin/bash
# buys_test.sh S : replay every decision from the stored chains of the three registered seeds on the test sets, one core per (set, seed)
S=$1; D=<LIGH_BIG>; cd <HOME>; export SEALED=open OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run() { for s in 0 1 2; do for st in $2; do taskset -c $(($1+s)) $S/gvenv/bin/python -I -B $S/r5/code/buys.py $S $D/sealed/pick $st final_s$s $S/r5/exp/buys/${st}_s$s.npz > $S/r5/exp/buys/${st}_s$s.txt 2>&1 || echo "FAILED $st $s"; done & done; }
run 40 "fbms_test spelke_all"; run 43 "davis345 cocopan"; run 46 "motion_test"; wait; date +%H:%M
