#!/bin/bash
# supp_chain.sh S "CORES" : after the four main sets (PREREG 19/12 20:35, appendix part), each step waits for memory first:
#   who sets the stop on the appendix sets (five systems) and for the two "plus" systems on the main sets; nesting of the masks;
#   questions about the masks of UnSAMv2 and SAM 2.1 on SpelkeBench, held-out motion and COCO (three seeds), and their summary.
S=$1; C="$2"; n=$(echo $C | wc -w); D=<LIGH_BIG>; F=$D/sealed_code_pick; cd <HOME>
V="$S/gvenv/bin/python -I -B"; c1=$(echo $C | cut -d' ' -f1); GB=$((10 + 2 * n))
for st in grabcut berkeley sbd pin_val cocopan; do bash $S/r5/exp/room.sh $GB 3; bash $S/r5/exp/stop_set.sh $S $st "sam_b sam21_l unsamv2 sam21_bp unsamv2p" "$C"; done
for st in fbms_test davis345 motion_test spelke_all; do bash $S/r5/exp/room.sh $GB 3; bash $S/r5/exp/stop_set.sh $S $st "sam21_bp unsamv2p" "$C"; done
for st in grabcut berkeley sbd pin_val cocopan; do taskset -c $c1 env OPENBLAS_NUM_THREADS=1 $V $F/nestmask.py $D/sealed/pick $D/out/nestmask.json sam_b,sam21_l,unsamv2 $st 2>&1 | tail -3 | cut -c1-300; done
for st in cocopan motion_test spelke_all; do for m in "unsamv2 0 10" "sam21_l 0 3"; do bash $S/r5/exp/room.sh $GB 3; bash $S/r5/exp/askmask_test.sh $S $st $m "0 1 2" "$C"; done; done
ADD=1 taskset -c $c1 env OPENBLAS_NUM_THREADS=1 $V $S/r5/code/askmask_json.py $D/sealed/pick $D/out/askmask.json 0,1,2 unsamv20,sam21_l0 spelke_all motion_test cocopan 2>&1 | tail -12 | cut -c1-400
date "+%F %T supp_chain done"
