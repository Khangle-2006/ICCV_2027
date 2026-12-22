#!/bin/bash
# curve.sh S CPUS WHO CLIPS SEED : the amount of video. WHO: ligh | dec. Same steps, same settings, a fixed random subset of the training clips (the subsets are nested); then the three development sets
S=$1; c=$2; who=$3; n=$4; s=$5; D=<LIGH_BIG>; L=$D/log; cd <HOME>
if [ $who = ligh ]; then
  CAP=256 $S/r4/gpy $c $S/r5/code/train9.py $S "R_c$n:extra=1,share=1,clicks=3,cp=.4,lam=0" --backbone dinov3_sp --extra 5+8 --beta 25 --steps 2400 --ev 2400 --frac ${FRAC:-.3} --seed $s --maxclips $n > $L/R_c${n}_s$s.txt 2>&1 && \
  MAXCLIPS=$n CAP=256 KEEP=0 SAVE=1 FRAC=${FRAC:-.3} $S/r4/gpy $c $S/r5/code/stage9.py $S R_c${n}_s$s $s A_c${n}_s$s "full:loss=focus,lam=0,two=0,wi=0" > $L/A_c${n}_s$s.txt 2>&1; grep -h "full" $L/A_c${n}_s$s.txt | tail -1 | cut -c1-400
else
  CAP=256 $S/r4/gpy $c $S/r5/code/dec9.py $S dec_c${n}_s$s --backbone dinov3_sp --extra 5+8 --multi 3 --trunk 3 --layers 5 --steps 4800 --seed $s --maxclips $n --frac ${FRAC:-.3} > $L/dec_c${n}_s$s.txt 2>&1; tail -1 $L/dec_c${n}_s$s.txt | cut -c1-500
fi; echo "$who $n $s done $(date +%H:%M)"
