"""All rings between two neighbouring stops of the belief split it in the same way. Which of them to ask about?   usage: ask3.py S DEVFILE STAGE2   (CPU, chain level)"""
import sys; S, dv, nm = sys.argv[1:4]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8); from ask2 import hull, ns, E, c, A
EPS = .1
for st, d in E.items():
    n = len(d['q']); z, ks = d['zoom'], d['ks']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
    with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
    look = Q.amax(2).argmax(1); q, i_ = Q[g, look], I[g, look]; LL = ns['lam'](ks)[look]; k_ = ks[look].float(); tot = I[:, 0, -1] * ks[0, -1] * z[look] ** 2; cov = i_ * (k_ + tot[:, None]) / (1 + i_); dk = torch.diff(k_, dim=1, prepend=torch.zeros(n, 1)); sh = (torch.diff(cov, dim=1, prepend=torch.zeros(n, 1)) / dk.clamp_min(1e-6)).clamp(0, 1); dup = dk <= 0; K = q.shape[1]; P0 = hull(q, ks[look]); idx = torch.arange(K)[None].expand(n, K)
    lk = k_.clamp_min(1).log()
    for rule in (('support', 1e-6), ('support', 1e-3), ('support', 1e-2), ('support', 3e-2), ('support', .1), ('near best', .002), ('near best', .005), ('near best', .01), ('near best', .02), ('near best', .05)):
        R = []
        for rep in range(8):
            torch.manual_seed(rep); p = P0.clone(); r = []; asked = dup.clone()
            for t in range(5):
                v = torch.einsum('nk,nkm->nm', p, LL); b = (q if t == 0 else v.masked_fill(dup, -1)).argmax(1); r.append(i_[g, b].mean().item()); w = torch.einsum('nk,nkm->nkm', p, LL).flip(1).cumsum(1).flip(1); o = w[:, :1] - w; up = p.flip(1).cumsum(1).flip(1)
                ev = ((1 - EPS) * w + EPS * o).amax(2) + ((1 - EPS) * o + EPS * w).amax(2); ev = ev.masked_fill(asked | (up <= 1e-4 * up[:, :1]) | (up >= up[:, :1] * (1 - 1e-4)), -9); s = ev.argmax(1); s0 = s[:, None]
                if rule[0] == 'support': live = p > rule[1] * p.sum(1, keepdim=True); a_ = torch.where(live & (idx < s0), idx, -1).amax(1).clamp_min(0); b_ = torch.where(live & (idx >= s0), idx, K).amin(1).clamp(max=K - 1)
                else: far = (ev < ev[g, s][:, None] - rule[1]) & (ev > -9) | (asked & ~dup); a_ = torch.where(far & (idx < s0), idx, -1).amax(1).clamp_min(0); b_ = torch.where(far & (idx > s0), idx - 1, K).amin(1).clamp(max=K - 1)
                tgt = (lk[g, a_] + lk[g, b_]) / 2; cand = (idx > a_[:, None]) & (idx <= b_[:, None]) & ~asked; e = (lk - tgt[:, None]).abs().masked_fill(~cand, 1e9); s = torch.where(cand.any(1), e.argmin(1), s)
                asked[g, s] = True; yes = torch.rand(n) < sh[g, s]; keep = (torch.arange(K)[None] >= s[:, None]) == yes[:, None]; p = p * torch.where(keep, 1 - EPS, EPS); p = p / p.sum(1, keepdim=True).clamp_min(1e-9)
            R.append(r)
        print(f'{st:12s} {rule}', [round(100 * x, 1) for x in np.mean(R, 0)], flush=True)
