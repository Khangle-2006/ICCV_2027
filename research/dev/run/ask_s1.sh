#!/bin/bash
# the question sets of seed 1 on the processor (the GPU is full); the motion set with six processes and only if there is room
S=$1; cd <HOME>; export CAP=256
python3 -I -B $S/r5/code/seal.py $S ours R_full_s1+final_s1 final_s1 cpu:36:8 ask_spelke ask_davis345
bash $S/r5/exp/room.sh 25 6; python3 -I -B $S/r5/code/seal.py $S ours R_full_s1+final_s1 final_s1 cpu:36:6 ask_motion
