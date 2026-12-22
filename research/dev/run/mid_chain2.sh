#!/bin/bash
# mid_chain2.sh S PID : the halving control of seed 2 on the processor, in place of the last round of mid_chain.sh (process PID), which opens eight large processes on the motion set as soon as 18 GB are free.
# Once seed 1 is scored the old script only waits for seed 2, and is stopped. The motion set now runs with four processes and more room. Same command, same model, same objects.
S=$1; OLD=$2; L=<LIGH_BIG>/log; O=<LIGH_BIG>/out; cd <HOME>; export CAP=256
until grep -q "ask_davis345 final_s1_mid: \(done\|FAILED\)" $L/seal_final_s1_mid.txt; do sleep 15; done; sleep 5
if tr '\0' ' ' < /proc/$OLD/cmdline | grep -q "r5/exp/mid_chain.sh"; then kill $OLD; date "+%H:%M old chain stopped"; else echo "process $OLD is not the old chain"; fi
until [ -f $O/final_s2.pt ]; do sleep 60; done; sleep 420
bash $S/r5/exp/room.sh 16 12; python3 -I -B $S/r5/code/seal.py $S ours R_full_s2+final_s2 final_s2_mid cpu:36:8 mid_spelke mid_davis345
bash $S/r5/exp/room.sh 19 12; python3 -I -B $S/r5/code/seal.py $S ours R_full_s2+final_s2 final_s2_mid cpu:36:4 mid_motion
