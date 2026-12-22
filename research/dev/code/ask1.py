"""Hard or soft cut after a reply?   usage: ask1.py S DEVFILE STAGE2   (CPU, chain level; the reply of a token of shell r is yes with the share of that shell that belongs to the object)"""
import sys; S, dv, nm = sys.argv[1:4]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path.insert(0, '<ROUND4>/research'); import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(6)
src = open(S + '/r5/code/stage9.py').read(); ns = {'nn': nn, 'torch': torch, 'math': math, 'gh': gh, 'F': F, 'dev': 'cpu'}; a, b = src.index('def lam(ks)'), src.index('def balance'); exec(src[a:b], ns); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']
for st, d in E.items():
    n = len(d['q']); z, ks = d['zoom'], d['ks']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
    with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
    look = Q.amax(2).argmax(1); q, i_ = Q[g, look], I[g, look]; P = ns['unmix'](Q, ks).float()[g, look]; LL = ns['lam'](ks)[look]; k_ = ks[look].float(); tot = I[:, 0, -1] * ks[0, -1] * z[look] ** 2; cov = i_ * (k_ + tot[:, None]) / (1 + i_); dk = torch.diff(k_, dim=1, prepend=torch.zeros(n, 1)); sh = (torch.diff(cov, dim=1, prepend=torch.zeros(n, 1)) / dk.clamp_min(1e-6)).clamp(0, 1); dup = dk <= 0; K = q.shape[1]; res = {}
    for eps in (0., .03, .1, .2, .3):
        R = []
        for rep in range(4):
            torch.manual_seed(rep); p = P.clone(); r = []
            for t in range(5):
                v = torch.einsum('nk,nkm->nm', p, LL); b = (q if t == 0 else v).argmax(1); r.append(i_[g, b].mean().item()); w = torch.einsum('nk,nkm->nkm', p, LL).flip(1).cumsum(1).flip(1); o = w[:, :1] - w; ev = ((1 - eps) * w + eps * o).amax(2) + ((1 - eps) * o + eps * w).amax(2); up = p.flip(1).cumsum(1).flip(1)
                ev = ev.masked_fill(dup | (up <= 1e-4 * up[:, :1]) | (up >= up[:, :1] * (1 - 1e-4)), -9); s = ev.argmax(1); yes = torch.rand(n) < sh[g, s]; keep = (torch.arange(K)[None] >= s[:, None]) == yes[:, None]; p = p * torch.where(keep, 1 - eps, eps); p = p / p.sum(1, keepdim=True).clamp_min(1e-9)
            R.append(r)
        res[eps] = [round(100 * x, 1) for x in np.mean(R, 0)]
    print(f'{st:12s} best stop {100 * i_.amax(1).mean():.1f} | ' + ' | '.join(f'eps {e}: {v}' for e, v in res.items()), flush=True)
