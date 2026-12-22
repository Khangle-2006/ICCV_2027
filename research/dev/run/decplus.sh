#!/bin/bash
# the mask decoder as a judge of the two "plus" systems (SAM 2.1 B+, UnSAMv2+): answers and masks are stored already, only the choice is made here
S=$1; D=<LIGH_BIG>; F=$D/sealed_code_pick; P=$D/sealed/pick; cd <HOME>; V="$S/gvenv/bin/python -I -B"; M=sam21_bp,unsamv2p
for st in fbms_test davis345 grabcut berkeley sbd motion_test spelke_all pin_val cocopan; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $V $S/r5/exp/pick9_par.py $F $P $P dec_s0,dec_s1,dec_s2 $st $M $2 2>&1 | grep -v -i "warn\|hugg" | tail -2
  S=$S ADD=1 OPENBLAS_NUM_THREADS=1 $V $F/pick_sum.py $P $D/out/stop_dec.json final_s0,final_s1,final_s2 "growth=growth,dec=dec_s0+dec_s1+dec_s2" $M $st 2>&1 | grep "|" | cut -c1-300; date "+%F %T $st done"
done
