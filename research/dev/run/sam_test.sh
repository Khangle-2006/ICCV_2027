#!/bin/bash
# sam_test.sh S FIRST : SAM ViT-B on the test sets. The embeddings are made on the GPU, set by set; every set is scored on the processor (frozen code) as soon as its embeddings are there.
S=$1; export SAM_FIRST=$2 CAP=256; cd <HOME>; L=<LIGH_BIG>/log; : > $L/sam_feat.txt
(for q in spelke_off:spelke cocopan@400:cocopan grabcut:grabcut berkeley:berkeley davis345:davis345 fbms_test:fbms pin_val@400:pin sbd@500:sbd pinpub_val@400:pinpub motion_test:motion; do
   until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -gt 3500 ]; do sleep 5; done; SEALED=open WHICH=all FRAC=.2 $S/r4/gpy 14-17 $S/r5/code/sam_feat.py $S ${q%:*} 2>&1 | grep -v -i "warn\|hugg" | tail -2 | cut -c1-300 >> $L/sam_feat.txt; echo "ready ${q#*:}" >> $L/sam_feat.txt; done) &
for s in spelke cocopan grabcut berkeley davis345 fbms pin sbd pinpub motion; do
  until grep -q "^ready $s$" $L/sam_feat.txt; do sleep 5; done
  python3 -I -B $S/r5/code/seal.py $S sam sam_vit_b_01ec64 sam_b cpu:18:6 $s 2>&1 | grep -v "^20.* sam_vit_b" | cut -c1-330
done; wait
