import sys, os; S = '<WORK>'; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research', '<ROOT>/code']; import numpy as np, torch
src = open(S + '/r5/code/engine9.py').read(); a, b = src.index('def belief('), src.index('def plan('); ns = dict(torch=torch); exec(src[a:b], ns)
rng = np.random.default_rng(0); w = [0, 0, 0]
def plain(s, q):
    keep = np.flatnonzero(np.diff(s, prepend=0) > 0); x, f = np.r_[0, s[keep] ** 2], np.r_[0, np.maximum.accumulate(s[keep] * q[keep])]; h = [0]
    for k in range(1, len(x)):
        while len(h) > 1 and (f[h[-1]] - f[h[-2]]) * (x[k] - x[h[-1]]) <= (f[k] - f[h[-1]]) * (x[h[-1]] - x[h[-2]]): h.pop()
        h.append(k)
    m = np.diff(f[h]) / np.diff(x[h]); p = np.zeros(len(s)); p[keep[np.array(h[1:]) - 1]] = np.sqrt(x[h[1:]]) * (m - np.r_[m[1:], 0]); return p
for _ in range(200):
    L, K, B = 3, int(rng.integers(2, 57)), 4; ks = np.sort(rng.integers(1, 1025, (L, K)), 1); q = rng.random((B, L, K)).astype(np.float32); q[..., 0] *= rng.random() > .3; P, Lam = ns['belief'](torch.from_numpy(q), torch.from_numpy(ks)); v = torch.einsum('blk,lkm->blm', P, Lam)
    for b_ in range(B):
        for l in range(L): dup = np.diff(ks[l], prepend=0) <= 0; p = plain(ks[l].astype(float), q[b_, l].astype(float)); w[0] = max(w[0], np.abs(p - P[b_, l].numpy()).max()); qq = np.where(dup, 0, q[b_, l]); w[1] = max(w[1], (qq - v[b_, l].numpy())[~dup].max()); w[2] = max(w[2], abs(v[b_, l].max().item() - qq.max()))
print('batched hull against the plain one; amount below the values; change of the maximum:', [f'{x:.1e}' for x in w])
