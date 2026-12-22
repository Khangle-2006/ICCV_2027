#!/bin/bash
# the rest of the beliefs, after the first GPU queue has ended (it stops at motion_test, which runs on the processor)
S=$1; P=$2; cd <HOME>; while kill -0 $P 2>/dev/null; do sleep 3; done; G='rule|fx_s0@0.1653,0.055,0.3329,0.0183,0.4966,0.1108,0.2466,0.4066,0.0821,0.0369|growth'; export FRAC=.15 NEED=2500 BS=6
python3 -I -B $S/r5/code/sealpick.py $S 68-71 multi "ours|R_full_s0+final_s0|final_s0;ours|R_full_s1+final_s1|final_s1;ours|R_full_s2+final_s2|final_s2;$G" grabcut berkeley cocopan pin_val sbd
