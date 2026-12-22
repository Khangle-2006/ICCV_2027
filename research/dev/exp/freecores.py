"""freecores.py N [SECONDS] : the N least busy cores (a core and its twin count together), space separated; never cores 0-3"""
import sys, time; n, sec = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1.
def read(): return {int(l.split()[0][3:]): [int(x) for x in l.split()[1:9]] for l in open('/proc/stat') if l.startswith('cpu') and l[3].isdigit()}
a = read(); time.sleep(sec); b = read(); busy = {c: 1 - (b[c][3] + b[c][4] - a[c][3] - a[c][4]) / max(sum(b[c]) - sum(a[c]), 1) for c in a}; P = len(busy) // 2
pair = sorted((busy[c] + busy[c + P], busy[c], c) for c in range(4, P)); print(' '.join(str(c if busy[c] <= busy[c + P] else c + P) for _, _, c in pair[:n]))
