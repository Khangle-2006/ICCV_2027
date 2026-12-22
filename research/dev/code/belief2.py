"""Sets of answers on the chain of the trusted look: exact plan for m, or one answer after the other, each the one that adds most to the expected best IoU (first = best value).   usage: belief2.py S DEVFILE STAGE2   (CPU)"""
import sys; S, dv, nm = sys.argv[1:4]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8); from ask2 import hull, ns, E, c, A
src = open(S + '/r5/code/engine9.py').read(); a, b = src.index('def plan('), src.index('def load_across'); exec(src[a:b], ns); plan = ns['plan']
for st, d in E.items():
    n = len(d['q']); z, ks = d['zoom'], d['ks']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
    with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
    look = Q.amax(2).argmax(1); q, y = Q[g, look], I[g, look]; LL = ns['lam'](ks)[look]; k_ = ks[look]; dup = torch.diff(k_, dim=1, prepend=torch.zeros(n, 1, dtype=torch.long)) <= 0; ph = hull(q, k_); print('==', st)
    print('   plan  ', [round(100 * y.gather(1, plan(ph, LL, m)).amax(1).mean().item(), 1) for m in (1, 2, 3, 4, 6, 8)])
    for floor in (0., .02, .05, .1):                                    # floor: a little belief everywhere (log-uniform), because the chain misses real regions
        u = (~dup).float(); p = ph + floor * ph.sum(1, keepdim=True) * u / u.sum(1, keepdim=True); have = torch.zeros(n, q.shape[1]); got = torch.zeros(n); o = []
        for t in range(8):
            j = q.masked_fill(dup, -1).argmax(1) if t == 0 else torch.einsum('nl,nkl->nk', p, torch.maximum(LL, have[:, None])).masked_fill(dup, -1).argmax(1); have = torch.maximum(have, LL[g, j]); got = torch.maximum(got, y[g, j]); o.append(round(100 * got.mean().item(), 1))
        print(f'   greedy, floor {floor}', [o[m - 1] for m in (1, 2, 3, 4, 6, 8)], flush=True)
