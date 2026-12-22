"""Reading the belief off the values: 300 multiplicative updates, or the least curve above the values that is a belief (a concave hull)? And which question: value of information, halving, random?
usage: ask2.py S DEVFILE STAGE2   (CPU, chain level of the trusted look; replies are drawn with the share of the ring that belongs to the object)"""
import sys; S, dv, nm = sys.argv[1:4]; import os; os.environ['CUDA_VISIBLE_DEVICES'] = ''; sys.path.insert(0, '<ROUND4>/research'); import torch, numpy as np, gh, math, torch.nn as nn, torch.nn.functional as F; torch.set_num_threads(8)
src = open(S + '/r5/code/stage9.py').read(); ns = {'nn': nn, 'torch': torch, 'math': math, 'gh': gh, 'F': F, 'dev': 'cpu'}; a, b = src.index('def lam(ks)'), src.index('def balance'); exec(src[a:b], ns); OUT = '<LIGH_BIG>/out'; E = torch.load(f'{OUT}/{dv}.pt', map_location='cpu', weights_only=False); c = torch.load(f'{OUT}/{nm}.pt', map_location='cpu', weights_only=False); A = c['args']; EPS = .1


def hull(q, ks):
    """values q (.., K) along chains with sizes ks (.., K, not decreasing) -> the p >= 0 of the least curve Lam p that is nowhere below q: s q(s) as a function of s^2 is replaced by its least concave, non-decreasing majorant"""
    s = ks.double(); live = torch.diff(s, dim=-1, prepend=s[..., :1] * 0) > 0; x = torch.cat([s[..., :1] * 0, s ** 2], -1); f = torch.cat([s[..., :1] * 0, s * q.double()], -1); live0 = torch.cat([torch.ones_like(live[..., :1]), live], -1); f = torch.where(live0, f, torch.full_like(f, -1e18)); top = f.amax(-1, keepdim=True); after = torch.arange(f.shape[-1], device=q.device) > f.argmax(-1, keepdim=True); f = torch.where(after & live0, top, f)
    dx = x[..., None, :] - x[..., :, None]; sl = torch.where((dx > 0) & live0[..., None, :] & live0[..., :, None], (f[..., None, :] - f[..., :, None]) / dx.clamp_min(1e-9), torch.full_like(dx, -1e18))            # slope from point i to point j > i
    up = sl.flip(-1).cummax(-1)[0].flip(-1); K1 = f.shape[-1]; i_, k_ = torch.arange(K1)[:, None], torch.arange(K1)[None]; up = torch.where((i_ < k_) & live0[..., :, None], up, torch.full_like(up, 1e18)); m = up.amin(-2)[..., 1:]                        # slope of the majorant on the piece that ends at stop k
    m = torch.where(live, m, torch.zeros_like(m)); nx = torch.zeros_like(m); run = torch.zeros_like(m[..., 0])
    for k in range(m.shape[-1] - 1, -1, -1): nx[..., k] = run; run = torch.where(live[..., k], m[..., k], run)
    return (s * (m - nx) * live).clamp_min(0).float()


if __name__ == "__main__":
    # self-test: hull is above q, is a belief, touches q at its maximum, and gives back exact beliefs
    rng = np.random.default_rng(0); bad = [0., 0., 0.]
    for _ in range(300):
        K = int(rng.integers(2, 40)); ks = torch.from_numpy(np.sort(rng.integers(1, 900, K))).long(); L = torch.minimum(ks[:, None], ks[None]).float() / torch.maximum(ks[:, None], ks[None]); q = torch.from_numpy(rng.random(K)).float(); q = q[torch.searchsorted(ks, ks)]; p = hull(q, ks); v = p @ L; bad[0] = max(bad[0], float((q - v).max())); bad[1] = max(bad[1], abs(float(v.max() - q.max()))); p0 = torch.from_numpy(rng.dirichlet(np.ones(K) * .3)).float() * (torch.diff(ks, prepend=ks[:1] * 0) > 0); bad[2] = max(bad[2], float((hull(p0 @ L, ks) - p0).abs().max()))
    print('self-test: largest amount below q, change of the maximum, error on exact beliefs:', [f'{x:.1e}' for x in bad], flush=True)
    for st, d in E.items():
        n = len(d['q']); z, ks = d['zoom'], d['ks']; net = ns['Across'](int(A['d']), int(A['layers']), drop=A['drop'], din=d['z'].shape[-1], own=int(A['own']), twoheads=int(A['two']), bel=int(A.get('bel', 0)), imag=int(A.get('imag', 0))); net.load_state_dict(c['sd']); net.eval(); I = d['iou'][:, :, 0].float(); g = torch.arange(n)
        with torch.no_grad(): Q = torch.sigmoid(torch.cat([net({k: d[k][i:i + 64].float() for k in ('z', 'q', 'w')}, torch.ones(min(64, n - i), len(z), dtype=torch.bool), ks, z) for i in range(0, n, 64)]))
        look = Q.amax(2).argmax(1); q, i_ = Q[g, look], I[g, look]; LL = ns['lam'](ks)[look]; k_ = ks[look].float(); tot = I[:, 0, -1] * ks[0, -1] * z[look] ** 2; cov = i_ * (k_ + tot[:, None]) / (1 + i_); dk = torch.diff(k_, dim=1, prepend=torch.zeros(n, 1)); sh = (torch.diff(cov, dim=1, prepend=torch.zeros(n, 1)) / dk.clamp_min(1e-6)).clamp(0, 1); dup = dk <= 0; K = q.shape[1]
        P = {'updates': ns['unmix'](Q, ks).float()[g, look], 'hull': hull(q, ks[look])}; print(f'== {st}  best stop {100 * i_.amax(1).mean():.1f} | sizes of the support above 1 %:', {k: round(float((p > .01 * p.sum(1, keepdim=True)).sum(1).float().mean()), 1) for k, p in P.items()}, '| mean |Lam p - q|:', {k: round(float((torch.einsum('nk,nkm->nm', p, LL) - q).abs()[~dup].mean()), 4) for k, p in P.items()}, '| same best stop:', {k: round(float((torch.einsum('nk,nkm->nm', p, LL).masked_fill(dup, -1).argmax(1) == q.masked_fill(dup, -1).argmax(1)).float().mean()), 3) for k, p in P.items()}, flush=True)
        for pn, P0 in P.items():
            for rule in ('value', 'halving', 'random ring'):
                R = []
                for rep in range(6):
                    torch.manual_seed(rep); p = P0.clone(); r = []; asked = dup.clone()
                    for t in range(4):
                        v = torch.einsum('nk,nkm->nm', p, LL); b = (q if t == 0 else v.masked_fill(dup, -1)).argmax(1); r.append(i_[g, b].mean().item()); w = torch.einsum('nk,nkm->nkm', p, LL).flip(1).cumsum(1).flip(1); o = w[:, :1] - w; up = p.flip(1).cumsum(1).flip(1)
                        ev = ((1 - EPS) * w + EPS * o).amax(2) + ((1 - EPS) * o + EPS * w).amax(2) if rule == 'value' else -(up / up[:, :1] - .5).abs() if rule == 'halving' else torch.rand(n, K); ev = ev.masked_fill(asked | (up <= 1e-4 * up[:, :1]) | (up >= up[:, :1] * (1 - 1e-4)), -9); s = ev.argmax(1); asked[g, s] = True; yes = torch.rand(n) < sh[g, s]; keep = (torch.arange(K)[None] >= s[:, None]) == yes[:, None]; p = p * torch.where(keep, 1 - EPS, EPS); p = p / p.sum(1, keepdim=True).clamp_min(1e-9)
                    R.append(r)
                print(f'   {pn:8s} {rule:12s}', [round(100 * x, 1) for x in np.mean(R, 0)], flush=True)
