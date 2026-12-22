#!/bin/bash
# FBMS-59 from its own site (unpacked into dl/fbms/x/); SegTrackv2 and MVP were only downloaded, during development
D=${LIGH_BIG:?set LIGH_BIG first}/dl
get() { [ -s "$2" ] || curl -sSL --retry 3 --create-dirs -A "Mozilla/5.0" -o "$2.part" "$1" && [ -f "$2.part" ] && mv "$2.part" "$2"; ls -la "$2"; }
get https://lmb.informatik.uni-freiburg.de/resources/datasets/fbms/FBMS_Testset.zip $D/fbms/FBMS_Testset.zip &
get https://lmb.informatik.uni-freiburg.de/resources/datasets/fbms/FBMS_Trainingset.zip $D/fbms/FBMS_Trainingset.zip &
get https://web.engr.oregonstate.edu/~lif/SegTrack2/SegTrackv2.zip $D/segtrack/SegTrackv2.zip &
get https://huggingface.co/datasets/sukays/mvp-seg/resolve/main/mvp-data.zip $D/mvp/mvp-data.zip &
wait
for z in FBMS_Testset.zip FBMS_Trainingset.zip; do mkdir -p "$D/fbms/x" && unzip -q -n "$D/fbms/$z" -d "$D/fbms/x"; done; echo xong
