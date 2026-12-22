#!/bin/bash
# everything about "who sets the stop" for one test set, as soon as the beliefs of three seeds and growth are there: values (frozen functions, several processes), summary, choice by size, nesting, belief test
# stop_set.sh S SET "MODELS" "CORES"
S=$1; st=$2; M=$3; C=$4; D=<LIGH_BIG>; P=$D/sealed/pick; F=$D/sealed_code_pick; cd <HOME>; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 THREADS=1; py="$S/gvenv/bin/python -I -B"; c1=$(echo $C | cut -d' ' -f1)
until python3 - $P $st <<'PY'
import glob, sys, os, subprocess
P, st = sys.argv[1:3]; ok = all(glob.glob(f'{P}/chain_{st}_{t}_p*.npz') for t in ('final_s0', 'final_s1', 'final_s2', 'growth'))
sys.exit(not (ok and f'chain_{st}_final_s0' in open('<LIGH_BIG>/log/sealpick.txt').read()))
PY
do sleep 5; done; sleep 2; date "+%H:%M:%S beliefs of $st are there"
$py $S/r5/exp/pick9_par.py $F $P $P final_s0,final_s1,final_s2,growth $st $(echo $M | tr ' ' ',') $(echo $C | tr ' ' ',') 2>&1 | grep -v -i "warn\|hugg"
S=$S ADD=1 taskset -c $c1 $py $F/pick_sum.py $P $D/out/stop.json final_s0,final_s1,final_s2 "growth=growth" $(echo $M | tr ' ' ',') $st 2>&1 | grep "|"
S=$S ADD=1 taskset -c $c1 $py $F/pick_area.py $P $D/out/stop_area.json final_s0,final_s1,final_s2 $(echo $M | tr ' ' ',') $st 2>&1 | grep "|"
