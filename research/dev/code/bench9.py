"""Fast stage-2 bench: everything stays on the GPU, several variants and seeds in one process.
usage: bench9.py S SEEDS OUT "name:key=val,key=val" ...        (keys: kind, res, wc, own, lam, temp, steps, layers, bal, w_kl)"""
import sys, os, time, json, math; sys.path.insert(0, '<ROUND4>/research'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, fuse8 as f8, fuse9 as f9
dev = 'cuda'; S, seeds, out = sys.argv[1], [int(s) for s in sys.argv[2].split(',')], sys.argv[3]; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.4'))); ZS = [1., 1.5, 2., 3.]; DEV = ('spelke_dev', 'coco_dev', 'davis_train')


def up(d, keys): return {k: (torch.from_numpy(d[k]).to(dev) if k in keys else d[k]) for k in d}
def inv_belief(q, K, live):                                                                       # (K^-1 v)+ : the belief hidden in a value curve
    v = torch.sigmoid(q).double(); k = K.double(); eye = torch.eye(k.shape[-1], device=dev, dtype=torch.double); Kl = torch.where(live[:, :, None] & live[:, None], k, eye); w = torch.linalg.solve(Kl[None], (v * live)[..., None])[..., 0]; return w.clamp_min(0).float() * live


class Net(f9.Belief):
    def __init__(s, kind='look', res=0, own=0, **kw): super().__init__(kind=kind, **kw); s.res, s.own_b = res, own; s.t = nn.Parameter(torch.tensor(1.)); s.cw = nn.Parameter(torch.tensor(1.))
    def forward(s, x, seen, ks, zoom):
        B, L, K, _ = x['z'].shape; f9.forward_keep(s, x, seen, ks, zoom); h = s.h; a = torch.where(seen[..., None], s.q(h)[..., 0], s.qi(h)[..., 0]); m = h.mean(2); live = s.live; a = a.masked_fill(~live[None], -1e4)
        if s.kind == 'free': v = a + (x['q'] * seen[..., None] if s.res else 0); s.c = torch.ones(B, L, device=dev); return v
        cl = torch.where(seen, s.cov(m)[..., 0], s.ci(m)[..., 0]) + 1.
        if s.res: w = inv_belief(x['q'], s.K, live); tot = w.sum(-1).clamp(1e-3, 1 - 1e-3); a = a + seen[..., None] * s.t * (w / tot[..., None] + 1e-3).log(); cl = cl + seen * s.cw * (f9.logit(tot) - 1.)
        c = torch.sigmoid(cl)
        if s.kind == 'look': pi = torch.softmax(a, -1); v = torch.einsum('lkm,blm->blk', s.K, pi); s.pi = pi
        else:
            la = ks.float().log() - 2 * math.log(2) * zoom.float().log2()[:, None]; wd = .15 * torch.exp(s.width); G = -((s.ax[:, None, None] - la[None]) ** 2) / (2 * wd ** 2); lw = s.look_w(m)[..., 0].masked_fill(~seen, -1e4); lp = torch.logsumexp(a[:, None] + G[None] + lw[:, None, :, None], (-1, -2)); p = torch.softmax(lp, -1); s.pi = p; v = torch.einsum('lkx,bx->blk', torch.exp(-(la[..., None] - s.ax).abs()), p)
        s.c = c; return f9.logit(c[..., None] * v)


def jepa(e, ks, live):
    """squared distance in region space between the predicted belief and the true region, seen from one growth chain:
    e' K^-1 e with K = IoU between the stops. K is a Markov kernel, so the form is a sum over neighbours (values AND slopes must match)."""
    r = (ks[:, :-1].float() / ks[:, 1:].float()); ok = live[:, 1:].float(); v = (1 - r ** 2).clamp_min(1e-3); return e[..., 0] ** 2 + ((e[..., 1:] - r * e[..., :-1]) ** 2 / v * ok).sum(-1)


def geo(net, d): net.K = f9.kernel(d['ks']); k = d['ks']; net.live = torch.cat([torch.ones(len(k), 1, device=dev, dtype=torch.bool), k[:, 1:] > k[:, :-1]], 1)


@torch.no_grad()
def evaluate(net, E, keep=False):
    net.eval(); o = {}; P = {}
    for st, d in E.items():
        geo(net, d); n = len(d['q']); Q = [net({k: d[k][a:a + 128].float() for k in ('z', 'q', 'w')}, torch.ones(min(128, n - a), len(d['zoom']), dtype=torch.bool, device=dev), d['ks'], d['zoom']) for a in range(0, n, 128)]; q = torch.cat(Q).reshape(n, -1); I = d['iou'].transpose(1, 2).reshape(n, d['iou'].shape[2], -1); b = q.argmax(1); r = I.gather(2, b[:, None, None].expand(-1, I.shape[1], 1))[..., 0]; o[st] = [round(float(v), 4) for v in r.mean(0)]; P[st] = (q.cpu().numpy(), r.cpu().numpy())
    return (o, P) if keep else o


def train(D, E, cfg, seed):
    a = dict(kind='look', res=0, wc=0., lam=1., temp=4., steps=1000, layers=3, bal=1., wi=.5, loss='bce', slope=1., lr=5e-4, bs=64, drop=.1, wpi=0.); a.update(cfg); torch.manual_seed(seed); n = len(D['q']); net = Net(a['kind'], a['res'], layers=int(a['layers']), drop=a['drop'], latent=False).to(dev); nn.init.normal_(net.q[-1].weight, std=.02); geo(net, D); ks, zo = D['ks'], D['zoom']; L, K = D['q'].shape[1:]; par = list(net.parameters()); opt = torch.optim.AdamW(par, lr=a['lr'], weight_decay=.05); T = int(a['steps']); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a['lr'], total_steps=T, pct_start=.1); net.train(); W = D['bw0'] * D['bal'] ** a['bal']; tl = torch.zeros(4, device=dev); t0 = time.time()
    for st in range(T):
        j = torch.randperm(n, device=dev)[:a['bs']]; x = {k: D[k][j].float() for k in ('z', 'q', 'w')}; I = D['iou'][j].float().clamp(0, 1); lv = D['live'][j].float(); w = W[j]; B = len(j); r = torch.rand(B, L, device=dev); k = torch.randint(1, L + 1, (B, 1), device=dev); seen = r.argsort(1).argsort(1) < k; q = net(x, seen, ks, zo)
        b = F.binary_cross_entropy_with_logits(q, I, reduction='none') + (I * I.clamp(1e-6, 1).log() + (1 - I) * (1 - I).clamp(1e-6, 1).log()); s_, u_ = seen[..., None].float() * lv, (~seen)[..., None].float() * lv; nm = lambda m: ((b * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1) * w).sum() / w.sum(); l1, li = nm(s_), nm(u_); qs = torch.where(seen[..., None], q, torch.full_like(q, -1e4)).reshape(B, -1); Is = torch.where(seen[..., None], I, torch.zeros_like(I)).reshape(B, -1); l2 = ((Is.max(-1)[0] - (torch.softmax(a['temp'] * qs, -1) * Is).sum(-1)) * w).sum() / w.sum(); lc = torch.zeros((), device=dev)
        if a['wc'] > 0 and net.kind != 'free': lc = (F.binary_cross_entropy(net.c.clamp(1e-5, 1 - 1e-5), I.amax(-1), reduction='none').mean(-1) * w).sum() / w.sum()
        if a['loss'] in ('jepa', 'mse'):
            e = torch.sigmoid(q) - I; pl = jepa(e, ks, net.live) if a['loss'] == 'jepa' else (e ** 2 * lv).sum(-1) * .125; sn = seen.float(); l1 = ((pl * sn).sum(1) / sn.sum(1) * w).sum() / w.sum(); li = ((pl * (1 - sn)).sum(1) / (1 - sn).sum(1).clamp_min(1) * w).sum() / w.sum()
        loss = l1 + a['lam'] * l2 + a['wi'] * li + a['wc'] * lc; opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step() if torch.isfinite(gn) else None; sch.step(); tl += torch.stack([l1, l2, li, lc]).detach()
    return net, (tl / T).cpu().numpy().round(4).tolist(), time.time() - t0


if __name__ == '__main__':
    V = []
    for s in sys.argv[4:]: nm, c = s.split(':'); V.append((nm, {k: (v if k in ('kind', 'loss') else float(v)) for k, v in (q.split('=') for q in c.split(',') if q)}))
    res = {}
    for sd in seeds:
        t0 = time.time(); rd = f'r3_order_s{sd}'; D = f8.loadset(S, f'train{sd}', rd, ZS); D = {k: D[k] for k in ('z', 'q', 'w', 'iou', 'live', 'ks', 'zoom', 'tok', 'nb')}; bal = f8.balance(D, 1.); bw = D['iou'].max((1, 2)).astype(np.float32) ** 2; D = up(D, ('z', 'q', 'w', 'iou', 'live', 'ks', 'zoom')); D['bal'], D['bw0'] = torch.from_numpy(bal).to(dev).float(), torch.from_numpy(bw).to(dev); E = {st: up({k: v for k, v in f8.loadset(S, st, rd, ZS).items() if k in ('z', 'q', 'w', 'iou', 'ks', 'zoom')}, ('z', 'q', 'w', 'iou', 'ks', 'zoom')) for st in DEV}; print('loaded seed', sd, len(D['q']), 'pokes', f'{time.time() - t0:.0f}s', flush=True)
        for nm, c in V:
            net, l, t = train(D, E, c, sd); o = evaluate(net, E); res.setdefault(nm, []).append(o); print(f'{nm:14s} s{sd}', ' '.join(f'{k.split("_")[0]} {v}' for k, v in o.items()), 'loss', l, f'{t:.0f}s', 'params', sum(p.numel() for p in net.parameters()), flush=True); torch.save(dict(sd=net.state_dict(), cfg=c), f'{S}/r5/b9_{out}_{nm}_s{sd}.pt')
        del D, E; torch.cuda.empty_cache()
    json.dump(res, open(f'{S}/r5/b9_{out}.json', 'w')); [print(f'{nm:14s} mean of {len(r)}', {k: np.mean([x[k] for x in r], 0).round(4).tolist() for k in DEV}) for nm, r in res.items()]
