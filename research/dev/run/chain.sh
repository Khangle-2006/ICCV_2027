#!/bin/bash
# chain.sh SEED SEALCPUS CLICKFIRST AFTER_TAG  : waits until the final model of SEED is trained, then scores it once on the sealed sets (GPU: one poke and questions; processor: clicks, as soon as the
# clicks of AFTER_TAG are done, so that they use the same cores one after the other) and makes every development analysis of this seed. Nothing is chosen here.
S=<WORK>; D=<LIGH_BIG>; L=$D/log; O=$D/out; s=$1; c=$2; f=$3; prev=$4; cd <HOME>; export CAP=256
until grep -q "^A_s$s separate" $L/A_s$s.txt 2>/dev/null && [ -f $O/final_s$s.pt ] && [ -f $O/dev_A_s$s.pt ]; do sleep 30; done; sleep 20; date "+%H:%M seed $s is trained"
(FRAC=.35 python3 -I -B $S/r5/code/seal.py $S ours R_full_s$s+final_s$s final_s$s gpu:$c spelke fbms cocopan pin motion pinpub ask_spelke ask_davis345 ask_motion > $L/chain_gpu_s$s.txt 2>&1; date "+%H:%M seed $s: sealed sets on the GPU done") &
(until [ -z "$prev" ] || grep -q "noc_sbd $prev: done" $L/seal_$prev.txt; do sleep 30; done; python3 -I -B $S/r5/code/seal.py $S ours R_full_s$s+final_s$s final_s$s cpu:$f:8 grabcut berkeley davis345 sbd > $L/chain_cpu_s$s.txt 2>&1; date "+%H:%M seed $s: clicks done") &
(FRAC=.2 $S/r4/gpy 64-67 $S/r5/code/calib9.py $S R_full_s$s A_s${s}_full,A_s${s}_regret,A_s${s}_separate,A_s${s}_imagined dev_A_s$s 1200 > $L/calib_s$s.txt 2>&1; date "+%H:%M seed $s: calibration done"
 FRAC=.12 $S/r4/gpy 64-67 $S/r5/code/order9.py $S R_full_s$s 1200 $O/order_s$s.json > $L/order_s$s.txt 2>&1; date "+%H:%M seed $s: orders done"
 FRAC=.25 $S/r4/gpy 64-67 $S/r5/code/ceil9.py $S dev_A_s$s final_s$s > $L/ceil_s$s.txt 2>&1; date "+%H:%M seed $s: ceiling done") &
(bash $S/r5/code/after_two.sh $s 2 4-5 14-15 16-17 44-45 46-47 48-49; taskset -c 4-5 env OPENBLAS_NUM_THREADS=1 $S/gvenv/bin/python -I -B $S/r5/code/decide.py $S $O/decide_s$s.json $O/dev_A_s$s.pt > $L/decide_s$s.txt 2>&1; date "+%H:%M seed $s: development analyses done") &
wait; for q in calib order ceil decide; do grep -l "Traceback" $L/${q}_s$s.txt; done; date "+%H:%M seed $s: all done"
