#!/bin/bash
# after_dec.sh S PID CPUS : when the process PID (training of the decoder, seed 1) has ended: the other backbones (first stage, seed 0), untrained growth on our own backbone in the same test, then less video (a quarter and a sixteenth of the clips, seed 0)
S=$1; p=$2; c=$3; L=<LIGH_BIG>/log; cd <HOME>
while kill -0 $p 2>/dev/null; do sleep 20; done
for v in dinov2_s:12 tips_b:12 pe_s:12 dinov3_s:25; do bash $S/r5/exp/room.sh 9 2; bash $S/r5/code/backbones.sh $c .2 "clicks=3,cp=.4" $v; date "+%H:%M backbone $v done"; done
CAP=256 $S/r4/gpy $c $S/r5/code/beta9.py $S dinov3_sp 25 2400 > $L/B0_dinov3_sp.txt 2>&1; tail -1 $L/B0_dinov3_sp.txt | cut -c1-200
for n in 1368 342; do bash $S/r5/exp/room.sh 9 2; FRAC=.2 bash $S/r5/exp/curve.sh $S $c ligh $n 0; done
date "+%F %T after_dec done"
