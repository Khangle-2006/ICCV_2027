#!/bin/bash
# s1_rest.sh S PID : when ask_s1.sh (PID) is done, the two single-poke sets of seed 1 that the full GPU stopped, on the processor
S=$1; cd <HOME>; export CAP=256; while kill -0 $2 2>/dev/null; do sleep 10; done
bash $S/r5/exp/room.sh 16 6; python3 -I -B $S/r5/code/seal.py $S ours R_full_s1+final_s1 final_s1 cpu:36:8 motion 2>&1 | grep -v "^20.* ours" | cut -c1-400
bash $S/r5/exp/room.sh 16 6; python3 -I -B $S/r5/code/seal.py $S ours R_full_s1+final_s1 final_s1 cpu:36:8 pinpub 2>&1 | grep -v "^20.* ours" | cut -c1-400
