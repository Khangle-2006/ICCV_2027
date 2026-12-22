#!/bin/bash
# decpick.sh S "SEEDS" "SETS" CPUS "CORES" "ALLSEEDS" : the mask decoder as a judge (PREREG 19/12 20:35, control "the mask closest to the answer of the mask decoder"):
#   its plain answers with the frozen code, once (one backbone pass for the given seeds), then the mask of every other system closest to them, and the summary with all seeds that exist (ALLSEEDS: "0 2").
S=$1; D=<LIGH_BIG>; F=$D/sealed_code_pick; P=$D/sealed/pick; cd <HOME>; M=sam_b,sam21_l,unsamv2; V="$S/gvenv/bin/python -I -B"; c1=$(echo $5 | cut -d' ' -f1)
J=$(for s in $2; do echo -n "dec|dec_s$s|dec_s$s;"; done); T=$(for s in $2; do echo -n "dec_s$s,"; done); A=$(for s in $6; do echo -n "dec_s$s+"; done)
for st in $3; do
  bash $S/r5/exp/room.sh 12 3; FRAC=.2 NEED=3000 BS=6 python3 -I -B $S/r5/code/sealpick.py $S $4 multi "${J%;}" $st 2>&1 | cut -c1-500
  bash $S/r5/exp/room.sh 16 2; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 THREADS=1 $V $S/r5/exp/pick9_par.py $F $P $P ${T%,} $st $M $(echo $5 | tr ' ' ',') 2>&1 | grep -v -i "warn\|hugg" | tail -4
  S=$S ADD=1 OPENBLAS_NUM_THREADS=1 taskset -c $c1 $V $F/pick_sum.py $P $D/out/stop_dec.json final_s0,final_s1,final_s2 "growth=growth,dec=${A%+}" $M $st 2>&1 | grep "|" | cut -c1-700; date "+%F %T decoder as a judge: $st done"
done
