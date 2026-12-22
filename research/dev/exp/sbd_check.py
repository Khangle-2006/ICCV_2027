"""SBD: does the loader read the archive as the public evaluation code does? Only counts and formats, no model."""
import sys, time; S = sys.argv[1]; sys.path.insert(0, S + '/r5/code'); import numpy as np, sets5; t = time.time()
I, M, N = sets5.load('sbd_train', 40); print('train rehearsal', len(I), I[0].shape, M[0].shape, M[0].dtype, 'same size', all(a.shape[:2] == b.shape for a, b in zip(I, M)), 'object share', round(float(np.mean([(m == 1).mean() for m in M])), 3), f'{time.time() - t:.1f}s')
from scipy.io import loadmat; r = sets5.D + '/sbd/x/benchmark_RELEASE/dataset'; ids = [x.strip() for x in open(r + '/val.txt')]; n = 0
for i in ids: g = loadmat(f'{r}/inst/{i}.mat')['GTinst'][0][0][0]; n += len(np.unique(g)) - (0 in g)
print('val: images', len(ids), 'objects', n, '(published: 2,857 images, 6,671 objects)', f'{time.time() - t:.1f}s')
