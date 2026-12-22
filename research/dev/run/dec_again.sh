#!/bin/bash
# seed 1 of the mask decoder once more (it was killed at 17:29 for lack of memory, before its first saved state); starts when the training of seed 2 of our model has left the machine
S=$1; L=<LIGH_BIG>/log; O=<LIGH_BIG>/out; cd <HOME>
[ -f $L/dec_s1.txt ] && mv $L/dec_s1.txt $L/dec_s1_stopped_1729.txt
until { grep -q "^A_s2 separate" $L/A_s2.txt 2>/dev/null && [ -f $O/final_s2.pt ]; } || [ -f $O/dec_s2.pt ]; do sleep 30; done; sleep 240
bash $S/r5/exp/room.sh 18 12; until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -ge 6000 ]; do sleep 30; done
date "+%H:%M start"; FRAC=.3 bash $S/r5/code/dec_all.sh 6-13 4800 1
