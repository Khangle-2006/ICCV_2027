"""Sizes of the targets of held-out motion (share of the picture that moves with the poke)."""
import sys, os; S = sys.argv[1]; sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work')
import torch; torch.set_num_threads(4)
import numpy as np, motset
r = motset.load(S, 'test'); M = r[2]; a = np.array([(np.asarray(m) == 1).mean() for m in M]); b = np.array([.002, .01, .05, .2]); h = np.histogram(a, [0, *b, 2])[0]
print(len(a), 'targets; shares below .2, .2-1, 1-5, 5-20, above 20 %:', h.tolist(), (100 * h / len(a)).round(1).tolist(), 'median', round(100 * float(np.median(a)), 2))
