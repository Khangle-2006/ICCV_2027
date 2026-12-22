#!/bin/bash
# curve2.sh S : the amount of video, on the empty GPU 1 (development sets only). Stage two for seed 0 (failed before for lack of GPU memory), then both stages for seeds 1 and 2, then the smallest subset
S=$1; D=<LIGH_BIG>; L=$D/log; cd <HOME>
two(){ MAXCLIPS=$2 CAP=256 KEEP=0 SAVE=0 FRAC=${4:-.42} $S/r4/gpy $1 $S/r5/code/stage9.py $S R_c$2_s$3 $3 A_c$2_s$3 "full:loss=focus,lam=0,two=0,wi=0" > $L/A_c$2_s$3.txt 2>&1; echo "two $2 s$3 $(date +%H:%M) $(grep -h '^full' $L/A_c$2_s$3.txt | tail -1 | cut -c1-260)"; }
one(){ CAP=256 $S/r4/gpy $1 $S/r5/code/train9.py $S "R_c$2:extra=1,share=1,clicks=3,cp=.4,lam=0" --backbone dinov3_sp --extra 5+8 --beta 25 --steps 2400 --ev 2400 --frac .12 --seed $3 --maxclips $2 > $L/R_c$2_s$3.txt 2>&1; echo "one $2 s$3 $(date +%H:%M)"; }
two 8-11 1368 0 & two 12-15 342 0 & wait
for s in 1 2; do one 8-11 1368 $s & one 12-15 342 $s & one 16-19 85 $s & wait; two 8-11 1368 $s & two 12-15 342 $s & wait; two 16-19 85 $s; done
one 16-19 85 0; two 16-19 85 0; date "+%F %T curve2 done"
