"""First look at questions: the belief over stops chooses a token, the truth says whether it belongs, the belief is cut there.   usage: ask0.py S DEVFILE STAGE2   (CPU, chain level)"""
import sys; S, dv, nm = sys.argv[1:4]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path.insert(0, S + '/r5/code'); sys.path.insert(0, '<ROUND4>/research'); import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8)
src = open(S + '/r5/code/stage9.py').read(); ns = {'nn': nn, 'torch': torch, 'math': math, 'gh': gh, 'F': F, 'dev': 'cpu'}; a, b = src.index('class Across'), src.index('def balance'); exec(src[a:b], ns); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']


def belief(q, ks, it=300):
    """q = Lam p with p >= 0 (multiplicative updates); what the chain cannot express stays as missing mass"""
    k = ks.float(); L = torch.minimum(k[:, None], k[None]) / torch.maximum(k[:, None], k[None]); p = torch.full_like(q, 1 / q.shape[-1]); n = L.sum(0)
    for _ in range(it): p = p * ((q / (p @ L).clamp_min(1e-6)) @ L) / n
    return p, L


for st, d in E.items():
    n = len(d['q']); z, ks = d['zoom'], d['ks']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
    with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
    for name, look in (('zoom 1 only', torch.zeros(n, dtype=torch.long)), ('trusted look', Q.amax(2).argmax(1))):
        q = Q[g, look]; K = ks[0].float() if name.startswith('zoom') else None; out = {m: [] for m in ('value', 'median', 'random', 'alternatives')}; i_ = I[g, look]; k_ = ks[look].float(); tot1 = I[:, 0, -1] * ks[0, -1]; tot = tot1 * z[look] ** 2; cov = i_ * (k_ + tot[:, None]) / (1 + i_); sh = torch.diff(cov, dim=1, prepend=torch.zeros(n, 1)) / torch.diff(k_, dim=1, prepend=torch.zeros(n, 1)).clamp_min(1e-6); dup = torch.diff(k_, dim=1, prepend=torch.zeros(n, 1)) <= 0
        P = torch.zeros_like(q); Ls = {}
        for l in look.unique().tolist(): j = look == l; P[j], Ls[l] = belief(q[j], ks[l])
        LL = torch.stack([Ls.get(l, torch.zeros(q.shape[1], q.shape[1])) for l in range(len(z))])[look]
        for mode in ('value', 'median', 'random'):
            torch.manual_seed(0); p = P.clone(); r = []
            for t in range(6):
                v = torch.einsum('nk,nkm->nm', p, LL); b = (q if t == 0 else v).argmax(1); r.append(i_[g, b].mean().item())
                up = p.flip(1).cumsum(1).flip(1)                                                    # mass of the stops that contain shell r
                if mode == 'value': M = torch.tril(torch.ones(q.shape[1], q.shape[1])); pm = p[:, None] * M.T[None]; pn = p[:, None] - pm; ev = torch.einsum('nrk,nkm->nrm', pm, LL).amax(2) + torch.einsum('nrk,nkm->nrm', pn, LL).amax(2)
                elif mode == 'median': ev = -(up / up[:, :1].clamp_min(1e-9) - .5).abs()
                else: ev = torch.rand_like(p) + 0 * up
                ev = ev.masked_fill(dup | (up <= 1e-6) | (up >= up[:, :1] * (1 - 1e-6)), -9); s = ev.argmax(1); yes = sh[g, s] > .5; keep = (torch.arange(q.shape[1])[None] >= s[:, None]) == yes[:, None]; p2 = p * keep; ok = p2.sum(1) > 1e-6; p = torch.where(ok[:, None], p2, p)
            out[mode] = [round(100 * x, 1) for x in r]
        r = []; best = torch.zeros(n); free = torch.ones_like(q, dtype=torch.bool); S_ = k_[:, :, None].minimum(k_[:, None]) / k_[:, :, None].maximum(k_[:, None])
        for t in range(8): j = torch.where(free, q, torch.full_like(q, -1)).argmax(1); best = torch.maximum(best, i_[g, j] * free.any(1)); free &= S_[g, j] < .5; r.append(round(100 * best.mean().item(), 1))
        print(f'{st:12s} {name:13s} best stop of the chain {100 * i_.amax(1).mean():.1f} | after 0..5 questions: by value {out["value"]}  by median {out["median"]}  random {out["random"]} | best of 1, 2, 4, 8 answers {[r[x] for x in (0, 1, 3, 7)]} | mass {float(P.sum(1).mean()):.2f} fit {float((torch.einsum("nk,nkm->nm", P, LL) - q).abs().mean()):.3f}', flush=True)
