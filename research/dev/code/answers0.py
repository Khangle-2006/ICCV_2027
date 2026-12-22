"""Best of m answers on the chain of the trusted look: the overlap rule against the exact optimum under the belief (dynamic programme over intervals).   usage: answers0.py S DEVFILE STAGE2   (CPU)"""
import sys; S, dv, nm = sys.argv[1:4]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path.insert(0, '<ROUND4>/research'); import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8)
src = open(S + '/r5/code/stage9.py').read(); ns = {'nn': nn, 'torch': torch, 'math': math, 'gh': gh, 'F': F, 'dev': 'cpu'}; a, b = src.index('def lam(ks)'), src.index('def balance'); exec(src[a:b], ns); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']


def plan(p, L, R):
    """p: n x K, L: n x K x K -> for r = 1..R the r stops (n x R lists) with the highest expected best IoU"""
    n, K = p.shape; V = torch.zeros(n, K, K); B = torch.zeros(n, K, K, dtype=torch.long); C = torch.cumsum(p[:, :, None] * L, 1)                 # C[j] = sum_{l<=j} p_l L_l.
    for i in range(K): v, k = (C[:, i:] - (C[:, i - 1:i] if i else 0)).max(2); V[:, i, i:], B[:, i, i:] = v, k
    W = V[:, 0].clone(); back = []; out = [B[:, 0, -1][:, None]]
    for r in range(1, R):
        cand = W[:, :-1, None] + V[:, 1:]                                                       # last interval starts at i = 1..K-1
        m = torch.triu(torch.ones(K, K, dtype=torch.bool))[1:]; w, i = cand.masked_fill(~m, -1).max(1); w[:, 0] = W[:, 0]; better = w > W; back.append(torch.where(better, i + 1, torch.zeros_like(i))); W = torch.where(better, w, W); ans = []; j = torch.full((n,), K - 1); g = torch.arange(n)
        for q in range(len(back) - 1, -1, -1): s = back[q][g, j]; ans.append(B[g, s, j]); j = torch.where(s > 0, s - 1, torch.zeros_like(j))
        ans.append(B[g, 0, j]); out.append(torch.stack(ans, 1))
    return out


for st, d in E.items():
    n = len(d['q']); z, ks = d['zoom'], d['ks']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
    with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
    look = Q.amax(2).argmax(1); q, i_ = Q[g, look], I[g, look]; P = ns['unmix'](Q, ks).float()[g, look]; L = ns['lam'](ks)[look]; R = plan(P, L, 8); free = torch.ones_like(q, dtype=torch.bool); best = torch.zeros(n); r = []
    for t in range(8): j = torch.where(free, q, torch.full_like(q, -1)).argmax(1); best = torch.maximum(best, i_[g, j] * free.any(1)); free &= L[g, j] < .5; r.append(round(100 * best.mean().item(), 1))
    u = [round(100 * i_.gather(1, a).amax(1).mean().item(), 1) for a in R]; f = [round(100 * torch.maximum(i_[g, q.argmax(1)], i_.gather(1, R[m - 1]).amax(1)).mean().item(), 1) for m in range(1, 8)]
    print(f'{st:12s} best of 1..8 | overlap rule {r} | optimal set {u} | best stop first, then the optimal m-1 {[u[0]] + f} | limit {100 * i_.amax(1).mean():.1f}', flush=True)
