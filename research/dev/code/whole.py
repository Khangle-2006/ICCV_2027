"""Check of the scorer with a prediction that needs no model: the whole image, for every segment (the benchmark paper lists this baseline)."""
import sys; S = sys.argv[1]; sys.path.insert(0, S + '/r5/code'); import numpy as np, official as o, h5py; from scipy.optimize import linear_sum_assignment
f = h5py.File(S + '/data/spelke_bench.h5', 'r'); A = []; K = sorted(f.keys())
for k in K: s = o.binary(np.asarray(f[k]['segment'][:])); A.append(o.scores(np.ones_like(s), s)[0])
A = np.array(A); print(len(A), 'images | whole image: AR %.4f mIoU A %.4f B %.4f strict %.4f strict AR %.4f' % tuple(A.mean(0)))
