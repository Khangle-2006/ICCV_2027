#!/bin/bash
# room.sh GB LOOKS : returns once at least GB gigabytes were available in LOOKS looks in a row, ten seconds apart (a program needs minutes to reach its full size)
n=0; until [ $n -ge $2 ]; do if [ $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) -ge $1 ]; then n=$((n+1)); else n=0; fi; sleep 10; done
