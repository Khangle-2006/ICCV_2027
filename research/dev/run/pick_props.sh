#!/bin/bash
# masks of the other systems on the test sets, main table first, then the sets of the supplement, then the larger models of each family
S=$1; cd <HOME>; R="python3 -I -B $S/r5/code/sealpick.py $S 64-67"; MAIN="fbms_test davis345 spelke_all motion_test"; MORE="cocopan pin_val grabcut berkeley sbd"
export FRAC=.2 NEED=2600
$R prop unsamv2 $MAIN; $R prop sam21_l $MAIN; $R prop unsamv2 $MORE; $R prop sam21_l $MORE
$R prop sam21_bp $MAIN $MORE; $R prop unsamv2p $MAIN $MORE
