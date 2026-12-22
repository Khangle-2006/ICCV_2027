import sys, os; S = sys.argv[1]; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, glob, cocopan
f = sorted(glob.glob(S + '/r5/one_cocopan_dev_*_p0.npz'))[0]; print(f); z = np.load(f, allow_pickle=True); R = z['R']; js = z['js']; g = z['group'].astype(str)
I, im, M, cen, grp = cocopan.load(S, 110, use_dev=True); print(len(M), len(R)); n = min(len(M), len(R)); a = np.array([(M[j] == 1).mean() for j in js]); t, p, b = R[:, 0], R[:, 1], R[:, -2]
for nm, s in (('all', np.ones(len(R), bool)), ('thing', np.array([x.startswith('thing') for x in g])), ('stuff', np.array([x.startswith('stuff') for x in g]))):
    for lo, hi in ((0, .002), (.002, .01), (.01, .05), (.05, .2), (.2, 1.)): k = s & (a >= lo) & (a < hi); print(f'{nm:6s} area {100 * lo:4.1f}-{100 * hi:5.1f} %  n {int(k.sum()):4d}  tokens {100 * t[k].mean():5.1f}  pixels {100 * p[k].mean():5.1f}  best of {R.shape[1] - 2}: {100 * b[k].mean():5.1f}')
