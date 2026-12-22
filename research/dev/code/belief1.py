"""How close are the true value curves of drawn masks to belief curves, and what do sets of answers planned under the two read-outs reach?   usage: belief1.py S DEVFILE STAGE2   (CPU, chain of the trusted look)"""
import sys; S, dv, nm = sys.argv[1:4]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8); from ask2 import hull, ns, E, c, A
src = open(S + '/r5/code/engine9.py').read(); a, b = src.index('def plan('), src.index('def load_across'); exec(src[a:b], ns); plan = ns['plan']
for st, d in E.items():
    n = len(d['q']); z, ks = d['zoom'], d['ks']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
    with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
    look = Q.amax(2).argmax(1); q, y = Q[g, look], I[g, look]; LL = ns['lam'](ks)[look]; k_ = ks[look]; dup = torch.diff(k_, dim=1, prepend=torch.zeros(n, 1, dtype=torch.long)) <= 0; live = ~dup
    py = hull(y, k_); v = torch.einsum('nk,nkm->nm', py, LL); gap = ((v - y) * live).sum(1) / live.sum(1); tot = I[:, 0, -1] * ks[0, -1] * z[look] ** 2; cov = y * (k_.float() + tot[:, None]) / (1 + y); dk = torch.diff(k_.float(), dim=1, prepend=torch.zeros(n, 1)); sh = torch.diff(cov, dim=1, prepend=torch.zeros(n, 1)) / dk.clamp_min(1e-6); ph = hull(q, k_); pu = ns['unmix'](Q, ks).float()[g, look]
    loss = 1 - y.amax(1); miss = 1 - py.sum(1); print(f'== {st}: true curves against the least belief curve above them: mean gap {gap.mean():.4f}, 95 % of objects below {gap.quantile(.95):.4f}, largest gap per object on average {((v - y) * live).amax(1).mean():.4f}; predicted curves: mean gap {((torch.einsum("nk,nkm->nm", ph, LL) - q) * live).sum(1).div(live.sum(1)).mean():.4f} | what the chain loses {loss.mean():.3f}, 1 - sum p {miss.mean():.3f}', flush=True)
    for nme, p in (('updates', pu), ('hull', ph)):
        o = []
        for m in (1, 2, 3, 4, 6, 8): j = plan(p, LL, m); o.append(round(100 * y.gather(1, j).amax(1).mean().item(), 1))
        print(f'   best of 1 2 3 4 6 8 planned under the {nme:8s}', o, flush=True)
    # the rule: next best value that overlaps less than half with the earlier ones (chain level: IoU = Lam)
    u = q.masked_fill(dup, -1).clone(); got = []; o = {}
    for t in range(8): j = u.argmax(1); got.append(torch.where(u[g, j] > -1, y[g, j], torch.zeros(n))); u = torch.where(LL[g, j] >= .5, torch.full_like(u, -1), u); o[t + 1] = round(100 * torch.stack(got).amax(0).mean().item(), 1)
    print('   next best value, overlap below one half     ', [o[m] for m in (1, 2, 3, 4, 6, 8)], '| best stop', round(100 * y.amax(1).mean().item(), 1), flush=True)
    # kinks of the hull as answers, by the value they have
    w = torch.einsum('nk,nkm->nm', ph, LL); o = []
    first = q.masked_fill(dup, -1).argmax(1)
    for m in (1, 2, 3, 4, 6, 8):
        j = plan(ph, LL, m); j[:, 0] = torch.where((j == first[:, None]).any(1), j[:, 0], first); o.append(round(100 * y.gather(1, j).amax(1).mean().item(), 1))
    print('   planned, the best single answer always among them', o, flush=True)
