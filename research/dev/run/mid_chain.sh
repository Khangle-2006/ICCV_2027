#!/bin/bash
# the remaining question sets on the processor, one after the other: DAVIS-345 of seed 0, then the stronger halving control of seeds 1 and 2
S=$1; L=<LIGH_BIG>/log; O=<LIGH_BIG>/out; cd <HOME>; export CAP=256
room() { until [ $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) -ge 18 ]; do sleep 30; done; }
until grep -q "ask_davis345 final_s0_mid: \(done\|FAILED\)" $L/seal_final_s0_mid.txt; do sleep 20; done
python3 -I -B $S/r5/code/seal.py $S ours R_full_s0+final_s0 final_s0 cpu:36:8 ask_davis345
for s in 1 2; do
  until [ -f $O/final_s$s.pt ]; do sleep 60; done; sleep 30; room
  python3 -I -B $S/r5/code/seal.py $S ours R_full_s$s+final_s$s final_s${s}_mid cpu:36:8 mid_motion mid_spelke mid_davis345
done
