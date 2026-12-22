#!/bin/bash
# quick rehearsal of every scorer with the code that will be frozen (2 objects per set)
S=<WORK>; cd <HOME>; export CAP=256 REH=${N:-2}; T=0.1653,0.055,0.3329,0.0183,0.4966,0.1108,0.2466,0.4066,0.0821,0.0369
python3 -I -B $S/r5/code/seal.py $S ours k40_s0+loss2_s0_f0 final_s0 gpu:20-21 spelke fbms motion cocopan pin pinpub davis_train ask_spelke ask_motion 2>&1 | grep "done\|FAILED\|rror" | cut -c1-220 &
python3 -I -B $S/r5/code/seal.py $S rule fx_s0@$T rule cpu:56:6 spelke fbms motion cocopan pin pinpub coco_dev 2>&1 | grep "done\|FAILED\|rror" | cut -c1-220 &
wait; echo rehearsal finished
