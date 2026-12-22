#!/bin/bash
# gq.sh MB CMD... : run one exploratory GPU job after the other (file lock), and only when MB megabytes are free on GPU 1
M=$1; shift; exec 9><WORK>/r5/exp/gpu.lock; flock 9
until [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 1) -gt $M ]; do sleep 5; done; "$@" 9>&-
