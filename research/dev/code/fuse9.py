"""Stage 2 with a BELIEF instead of free values. For look l the network gives a distribution pi_l over the stop at which the moving thing
ends and a coverage c_l (how well this look can draw it at all); the values follow in closed form, q_l = c_l K_l pi_l with
K_l[k,m] = IoU(S_k, S_m) = min(n_k, n_m) / max(n_k, n_m).      usage: fuse9.py S READER NAME [--key value]"""
import sys, os, time, json, math; sys.path.insert(0, '<ROUND4>/research')
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, fuse8 as f8, gh
dev = f8.dev


def kernel(ks): k = ks.float(); return torch.minimum(k[:, :, None], k[:, None]) / torch.maximum(k[:, :, None], k[:, None])          # L,K,K
def logit(p, e=1e-5): p = p.clamp(e, 1 - e); return p.log() - (1 - p).log()


class Belief(f8.Combine):
    """kind 'look': one belief per look; 'shared': one belief over the log-area of the thing, common to all looks (a thing has one size),
    plus one coverage per look"""
    def __init__(s, kind='look', bins=64, **kw):
        super().__init__(resid=False, **kw); d = kw.get('d', 128); s.kind = kind; s.cov = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)); s.ci = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)); s.register_buffer('ax', torch.linspace(math.log(.25), math.log(1024.), bins)); s.width = nn.Parameter(torch.tensor(0.)); s.scale = nn.Parameter(torch.tensor(1.)); s.look_w = nn.Linear(d, 1)
        nn.init.zeros_(s.look_w.weight); nn.init.zeros_(s.look_w.bias)

    def forward(s, x, seen, ks, zoom, shift=None, O=None):
        q0, im = super().forward(x, seen, ks, zoom, shift, O); B, L, K = q0.shape; h = s.h; m = h.mean(2); c = torch.sigmoid(torch.where(seen, s.cov(m)[..., 0], s.ci(m)[..., 0]) + 1.); live = torch.cat([torch.ones(L, 1, device=dev, dtype=torch.bool), ks[:, 1:] > ks[:, :-1]], 1); a = q0.masked_fill(~live[None], -1e4)
        if s.kind == 'look': pi = torch.softmax(a, -1); v = torch.einsum('lkm,blm->blk', s.K, pi); s.pi = pi
        else:
            la = ks.float().log() - 2 * math.log(2) * zoom.float().log2()[:, None]; wd = .15 * torch.exp(s.width); G = -((s.ax[:, None, None] - la[None]) ** 2) / (2 * wd ** 2); lw = s.look_w(m)[..., 0].masked_fill(~seen, -1e4); lp = torch.logsumexp(a[:, None] + G[None] + lw[:, None, :, None], (-1, -2)); p = torch.softmax(lp, -1); s.p = p; v = torch.einsum('lkx,bx->blk', torch.exp(-(la[..., None] - s.ax).abs()), p)
        s.c = c; return logit(c[..., None] * v), im


def forward_keep(s, x, seen, ks, zoom, shift=None, O=None):                                      # the old forward, but it keeps the states
    B, L, K, _ = x['z'].shape; lk = ks.float().log()[None]; lz = zoom.float().log2()[None, :, None].expand(1, L, K); la = lk - 2 * math.log(2) * lz; w = la[..., None] * torch.arange(1, 5, device=dev) * .45; g = s.geo(torch.cat([w.sin().expand(B, -1, -1, -1), w.cos().expand(B, -1, -1, -1), (la.expand(B, L, K) / 3 - 1)[..., None], (lk / 3 - 1).expand(B, L, K)[..., None], lz.expand(B, L, K)[..., None]], -1))
    p = torch.sigmoid(x['q']); o = torch.stack([x['q'] / 2, p, (x['q'] - x['q'].amax(-1, keepdim=True)) / 2], -1); v = seen[..., None, None].float(); h = s.n(v * (s.st(x['z']) + s.own(o) + s.win(x['w'])) + (1 - v) * s.mask + g).reshape(B, L * K, -1); lid = torch.arange(L, device=dev).repeat_interleave(K); same = lid[None] == lid[:, None]; al = seen[:, lid][:, None] | same[None]; bias = torch.zeros(al.shape, device=dev).masked_fill(~al, float('-inf')).repeat_interleave(s.heads, 0); h = s.no(s.tr(h, mask=bias)).reshape(B, L, K, -1); s.h = h; s.g = None
    return torch.where(seen[..., None], s.q(h)[..., 0], s.qi(h)[..., 0]), (s.im(h) if s.im is not None else None)


f8.Combine.forward_old = f8.Combine.forward


def train(S, reader, a, E, D, verbose=True):
    torch.manual_seed(a.seed); np.random.seed(a.seed); n = len(D['q']); ks, zo = torch.from_numpy(D['ks']).to(dev), torch.from_numpy(D['zoom']).to(dev).float(); L, K = D['q'].shape[1:]; f8.Combine.forward = forward_keep; net = Belief(a.kind, d=a.d, layers=a.layers, drop=a.drop, din=D['z'].shape[-1], latent=False).to(dev); nn.init.normal_(net.q[-1].weight, std=.02); net.K = kernel(ks); par = list(net.parameters()); opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1); net.train(); tl = np.zeros(4); t0 = time.time(); bw = D['iou'].max((1, 2)).astype(np.float32) ** a.fitpow * f8.balance(D, a.bal); hist = []
    for st in range(a.steps):
        j = np.sort(np.random.choice(n, a.bs, replace=False)); x = f8.tens(D, j); I = torch.from_numpy(D['iou'][j]).to(dev).float().clamp(0, 1); lv = torch.from_numpy(D['live'][j]).to(dev).float(); w = torch.from_numpy(bw[j]).to(dev); B = len(j); r = torch.rand(B, L, device=dev); k = torch.randint(1, L + 1, (B, 1), device=dev); seen = r.argsort(1).argsort(1) < k
        q, _ = net(x, seen, ks, zo); b = F.binary_cross_entropy_with_logits(q, I, reduction='none') + (I * I.clamp(1e-6, 1).log() + (1 - I) * (1 - I).clamp(1e-6, 1).log()); s_, u_ = seen[..., None].float() * lv, (~seen)[..., None].float() * lv; nm = lambda m: ((b * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1) * w).sum() / w.sum(); l1, li = nm(s_), nm(u_); qs = torch.where(seen[..., None], q, torch.full_like(q, -1e4)).reshape(B, -1); Is = torch.where(seen[..., None], I, torch.zeros_like(I)).reshape(B, -1); l2 = ((Is.max(-1)[0] - (torch.softmax(a.temp * qs, -1) * Is).sum(-1)) * w).sum() / w.sum(); lc = torch.zeros((), device=dev)
        if a.wc > 0: m = I.amax(-1); lc = ((F.binary_cross_entropy(net.c.clamp(1e-5, 1 - 1e-5), m, reduction='none')).mean(-1) * w).sum() / w.sum()
        loss = l1 + a.lam * l2 + a.wi * li + a.wc * lc; opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step() if torch.isfinite(gn) else None; sch.step(); tl += [float(v.detach()) for v in (l1, l2, li, lc)]
        if (st + 1) % (a.steps // a.evals) == 0: hist.append(dict(step=st + 1, sec=round(time.time() - t0), loss=(tl / (a.steps // a.evals)).round(4).tolist(), **f8.summary(score(net, E), E))); tl[:] = 0; net.train(); print(json.dumps(hist[-1]), flush=True) if verbose else None
    return net, hist


def score(net, E):
    net.eval(); R = {}; keep = net.K
    for st, d in E.items():
        n = len(d['q']); ks, zo = torch.from_numpy(d['ks']).to(dev), torch.from_numpy(d['zoom']).to(dev).float(); net.K = kernel(ks); Q, C, P = [], [], []
        with torch.no_grad():
            for a in range(0, n, 64): x = f8.tens(d, np.arange(a, min(a + 64, n))); Q.append(net(x, torch.ones(len(x['q']), len(zo), dtype=torch.bool, device=dev), ks, zo)[0].cpu().numpy()); C.append(net.c.cpu().numpy()); P.append((net.pi if net.kind == 'look' else net.p).cpu().numpy())
        R[st] = dict(q=np.concatenate(Q), c=np.concatenate(C), p=np.concatenate(P), roll={})
    net.K = keep; return R


if __name__ == '__main__':
    ap = f8.parser(); ap.add_argument('--kind', default='look'); ap.add_argument('--wc', type=float, default=0.); a = ap.parse_args(); torch.cuda.set_per_process_memory_fraction(a.frac); E = {st: f8.loadset(a.S, st, a.reader, f8.zs(a)) for st in a.sets.split(',')}; D = f8.loadset(a.S, f'train{a.tr}', a.reader, f8.zs(a)); seeds = [a.seed] if a.seed >= 0 else [0, 1, 2]
    for sd in seeds: a.seed = sd; net, hist = train(a.S, a.reader, a, E, D); torch.save(dict(sd=net.state_dict(), args=vars(a), hist=hist), f'{a.S}/r5/{a.name}_s{sd}.pt'); print(a.name, sd, 'params', sum(p.numel() for p in net.parameters()), flush=True)
