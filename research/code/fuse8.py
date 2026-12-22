"""Stage 2: combine the looks that were taken, imagine the ones that were not (JEPA), decide where to look next and when to answer.
Trained on cached readings (cache8.py) of motion-labelled pokes; scored on the cached dev sets. One run takes about a minute.
usage: fuse8.py S READER NAME [--key value ...]"""
import sys, os, time, json, math, argparse; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, gh, overlap8
dev = os.environ.get('DEV', 'cuda'); DT, NF = 64, gh.NF


class Combine(nn.Module):
    """(the eval fast path of nn.TransformerEncoderLayer reads an additive mask as true/false, so it is switched off below)
    tokens: (look l, prefix k). A look that was taken carries its reader state; a look that was not taken is a mask token that only
    knows its zoom and radius. Taken looks attend to all taken looks; a mask token attends to the taken looks and to its own look."""
    def __init__(s, d=128, layers=3, heads=4, drop=0.1, din=128, latent=True, resid=True, indep=False, over=False, gain=False):
        super().__init__(); s.st = nn.Linear(din, d); s.own = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d)); s.win = nn.Linear(9, d); s.geo = nn.Sequential(nn.Linear(11, d), nn.GELU(), nn.Linear(d, d)); s.mask = nn.Parameter(torch.zeros(d)); s.n = nn.LayerNorm(d); s.tr = gh.tower(d, heads, layers, drop); [setattr(l, 'activation_relu_or_gelu', 0) for l in s.tr.layers]; s.no = nn.LayerNorm(d); s.q = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)); s.qi = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)); s.im = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, DT + NF)) if latent else None; s.gn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)) if gain else None; s.resid, s.indep = resid, indep; nn.init.zeros_(s.q[-1].weight); nn.init.zeros_(s.q[-1].bias); s.register_buffer('m', torch.zeros(DT + NF)); s.register_buffer('s', torch.ones(DT + NF)); s.heads = heads; s.over = nn.Parameter(torch.linspace(0, 2, heads)) if over else None

    def forward(s, x, seen, ks, zoom, shift=None, O=None):
        """x: z B,L,K,din ; q B,L,K ; w B,L,K,9 ; seen B,L bool ; O: IoU between all regions (used only between looks that were taken;
        otherwise the ratio of the two areas, which is all that is known before looking). -> q for taken looks (refined) / not taken (imagined), predicted reading"""
        B, L, K, _ = x['z'].shape; lk = ks.float().log()[None]; lz = zoom.float().log2()[None, :, None].expand(1, L, K); sh = 0. if shift is None else shift[:, None, None]; la = lk - 2 * math.log(2) * lz + sh; w = la[..., None] * torch.arange(1, 5, device=dev) * .45; la_, lz_ = la.expand(B, L, K), (lz - sh / (2 * math.log(2))).expand(B, L, K); g = s.geo(torch.cat([w.sin().expand(B, -1, -1, -1), w.cos().expand(B, -1, -1, -1), (la_ / 3 - 1)[..., None], (lk / 3 - 1).expand(B, L, K)[..., None], lz_[..., None]], -1))
        p = torch.sigmoid(x['q']); o = torch.stack([x['q'] / 2, p, (x['q'] - x['q'].amax(-1, keepdim=True)) / 2], -1); v = seen[..., None, None].float(); h = s.n(v * (s.st(x['z']) + s.own(o) + s.win(x['w'])) + (1 - v) * s.mask + g).reshape(B, L * K, -1); lid = torch.arange(L, device=dev).repeat_interleave(K); same = lid[None] == lid[:, None]; al = same[None].expand(B, -1, -1) if s.indep else (seen[:, lid][:, None] | same[None])
        bias = torch.zeros(al.shape, device=dev).masked_fill(~al, float('-inf'))
        if s.over is None: bias = bias.repeat_interleave(s.heads, 0)
        else:
            ar = la.expand(1 if shift is None else B, L, K).reshape(-1, L * K); ra = torch.exp(-(ar[:, :, None] - ar[:, None]).abs()); sv = seen[:, lid]; V = torch.where(sv[:, :, None] & sv[:, None], O if O is not None else ra, ra.expand(B, -1, -1)); bias = (bias[:, None] + s.over[None, :, None, None] * (V + .02).log()[:, None]).reshape(B * s.heads, L * K, L * K)
        h = s.no(s.tr(h, mask=bias)).reshape(B, L, K, -1); q = s.q(h)[..., 0] + (x['q'] if s.resid else 0); s.g = s.gn(h.mean(2))[..., 0] if s.gn is not None else None; return torch.where(seen[..., None], q, s.qi(h)[..., 0]), (s.im(h) if s.im is not None else None)


def best(q, iou):
    n = len(q); b = q.reshape(n, -1).argmax(1); return iou.transpose(0, 2, 1, 3).reshape(n, iou.shape[2], -1)[np.arange(n), :, b], b // q.shape[2]


LOOKWISE = ('z', 'q', 'w', 'tgt', 'live', 'shell', 'win', 'iou', 'tok')


def loadset(S, st, name, zset=None):
    """cached readings; zset: keep only these zooms"""
    f = np.load(f'{S}/r4/looks/c8_{st}_{name}.npz'); d = {k: f[k] for k in f.files}
    if zset:
        j = [i for i, z in enumerate(d['zoom']) if min(abs(z - t) for t in zset) < .05]; d.update({k: d[k][:, j] for k in LOOKWISE if k in d}); d.update({k: d[k][j] for k in ('ks', 'zoom', 'grid') if k in d})
    return d


def tens(d, j): return {k: torch.from_numpy(d[k][j]).to(dev).float() for k in ('z', 'q', 'w')}


def regions(d, j): return overlap8.overlap(overlap8.raster(torch.from_numpy(d['shell'][j]).to(dev), torch.from_numpy(d['win'][j]).to(dev).float(), d['grid'], d['q'].shape[2]))


@torch.no_grad()
def rollout(net, x, I, ks, zoom, policy, gen, start, fixed=None, size=140., O=None):
    """looks one after the other, starting at zoom 1. I: B,T,L,K IoU per target. -> answers B,T,steps ; q of the answer ; best imagined q ; order"""
    B, L, K = x['q'].shape; seen = torch.zeros(B, L, dtype=torch.bool, device=dev); seen[:, start] = True; ans, val, im, tk = [], [], [], [torch.full((B,), start, device=dev)]; la = ks.float() / zoom.float()[:, None] ** 2
    for t in range(L):
        q = torch.sigmoid(net(x, seen, ks, zoom, O=O)[0]); a = torch.where(seen[..., None], q, torch.full_like(q, -1.)).reshape(B, -1).max(-1); ans.append(I.reshape(B, I.shape[1], -1).gather(2, a[1][:, None, None].expand(-1, I.shape[1], 1))[..., 0]); val.append(a[0]); qi = torch.where(seen[..., None], torch.full_like(q, -1.), q).amax(-1); g = torch.where(seen, torch.full_like(net.g, -9.), net.g) if net.g is not None else None; im.append(qi.amax(-1) if g is None else g.amax(-1))
        if t == L - 1: break
        if policy == 'imagine': nx = qi.argmax(-1)
        elif policy == 'gain': nx = g.argmax(-1)
        elif policy == 'random': nx = torch.multinomial((~seen).float(), 1, generator=gen)[:, 0]
        elif policy == 'fixed': nx = torch.full((B,), fixed[t], device=dev)
        elif policy == 'size': nx = torch.where(seen, 1e9, ((la.reshape(-1)[a[1]][:, None] * zoom.float()[None] ** 2).log() - math.log(size)).abs()).argmin(-1)
        elif policy == 'oracle': nx = torch.where(seen, -1., I[:, 0].amax(-1)).argmax(-1)
        seen = seen.clone(); seen[torch.arange(B), nx] = True; tk.append(nx)
    return [torch.stack(v, -1) for v in (ans, val, im, tk)]


@torch.no_grad()
def score(net, E, mx=None, bs=64, roll=()):
    net.eval(); R = {}
    for st, d in E.items():
        n = len(d['q']); ks, zo = torch.from_numpy(d['ks']).to(dev), torch.from_numpy(d['zoom']).to(dev).float(); L = len(zo); Q, Q1, O = [], [], {}; gen = torch.Generator(dev); gen.manual_seed(0)
        for a in range(0, n, bs):
            j = np.arange(a, min(a + bs, n)); x = tens(d, j); V = regions(d, j) if net.over is not None else None; Q.append(net(x, torch.ones(len(j), L, dtype=torch.bool, device=dev), ks, zo, O=V)[0].cpu().numpy())
            I = torch.from_numpy(d['iou'][j]).to(dev).float().transpose(1, 2); start = int(np.abs(d['zoom'] - 1).argmin())
            for p in roll: r = rollout(net, x, I, ks, zo, p.split(':')[0], gen, start, [int(np.abs(d['zoom'] - float(v)).argmin()) for v in p.split(':')[1].split('>')] if ':' in p else None, O=V); O.setdefault(p, []).append([v.cpu().numpy() for v in r])
        R[st] = dict(q=np.concatenate(Q), roll={p: [np.concatenate([b[i] for b in v]) for i in range(4)] for p, v in O.items()})
    return R


def summary(R, E):
    o = {}
    for st, r in R.items():
        d = E[st]; a, w = best(r['q'], d['iou']); n = len(a); q0 = d['q'].astype(np.float32) - 100 * (d['w'][..., -1] > 0); o[st] = dict(all=a[:, 0].mean().round(4).item(), **({'grp': a[:, 1].mean().round(4).item()} if a.shape[1] > 1 else {}), own=best(q0, d['iou'])[0][:, 0].mean().round(4).item(), **{p: v[0][:, 0].mean(0).round(3).tolist() for p, v in r['roll'].items()})
    return o


def balance(D, pw, cap=8.):
    """weights that flatten the size distribution (tokens at zoom 1) separately for whole frames and for mosaics: in whole frames small
    things hardly ever move, and the network would learn that a small thing in a natural picture must be a part of something larger"""
    if not pw: return 1.
    A = D['tok'][:, int(np.abs(D['zoom'] - 1).argmin())].astype(np.float32); b = np.digitize(A, [4, 8, 16, 32, 64, 128]); w = np.ones(len(A), np.float32)
    for m in (1, 2, 4):
        j = D['nb'] == m; c = np.bincount(b[j], minlength=7) / max(j.sum(), 1); v = np.minimum((1 / np.maximum(c, 1e-6) / 7) ** pw, cap); w[j] = v[b[j]]; w[j] /= w[j].mean()
    return w


def train(S, reader, a, E, verbose=True, D=None):
    torch.manual_seed(a.seed); np.random.seed(a.seed); D = D or loadset(S, f'train{a.tr}', reader, zs(a)); n = len(D['q']); ks, zo = torch.from_numpy(D['ks']).to(dev), torch.from_numpy(D['zoom']).to(dev).float(); L, K = D['q'].shape[1:]; net = Combine(a.d, a.layers, drop=a.drop, din=D['z'].shape[-1], latent=a.wj > 0, resid=bool(a.resid), indep=bool(a.indep), over=bool(a.over), gain=a.wg > 0).to(dev); t = torch.from_numpy(D['tgt'][::7].astype(np.float32)).reshape(-1, DT + NF); net.m.copy_(t.mean(0)); net.s.copy_(t.std(0).clamp_min(1e-3)); par = list(net.parameters()); opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1); net.train(); tl = np.zeros(4); t0 = time.time(); bw = D['iou'].max((1, 2)).astype(np.float32) ** a.fitpow * balance(D, a.bal); hist = []; ids = np.flatnonzero(D['im'] < a.nim) if a.nim else np.arange(n)
    for st in range(a.steps):
        j = np.sort(np.random.choice(ids, a.bs, replace=False)); x = tens(D, j); I = torch.from_numpy(D['iou'][j]).to(dev).float().clamp(0, 1); lv = torch.from_numpy(D['live'][j]).to(dev).float(); w = torch.from_numpy(bw[j]).to(dev); B = len(j); r = torch.rand(B, L, device=dev); k = torch.randint(1, L + 1, (B, 1), device=dev); seen = r.argsort(1).argsort(1) < k; shift = (torch.rand(B, device=dev) * 2 - 1) * a.gauge if a.gauge else None
        q, p = net(x, seen, ks, zo, shift, regions(D, j) if a.over else None); b = F.binary_cross_entropy_with_logits(q, I, reduction='none') + (I * I.clamp(1e-6, 1).log() + (1 - I) * (1 - I).clamp(1e-6, 1).log()); s_, u_ = seen[..., None].float() * lv, (~seen)[..., None].float() * lv; nm = lambda m: ((b * m).sum((1, 2)) / m.sum((1, 2)).clamp_min(1) * w).sum() / w.sum(); l1, li = nm(s_), nm(u_); qs = torch.where(seen[..., None], q, torch.full_like(q, -1e4)).reshape(B, -1); Is = torch.where(seen[..., None], I, torch.zeros_like(I)).reshape(B, -1); l2 = ((Is.max(-1)[0] - (torch.softmax(a.temp * qs, -1) * Is).sum(-1)) * w).sum() / w.sum(); lj = torch.zeros((), device=dev)
        if a.wj > 0: T = (torch.from_numpy(D['tgt'][j]).to(dev).float() - net.m) / net.s; e = F.smooth_l1_loss(p, T, reduction='none').mean(-1); lj = (e * u_).sum() / u_.sum().clamp_min(1)
        lg = torch.zeros((), device=dev)
        if a.wg > 0:
            g = net.g; un = ~seen; ok = un.any(1); z = torch.multinomial(un.float() + 1e-9, 1)[:, 0]; s2 = seen.clone(); s2[torch.arange(B, device=dev), z] = True; net.eval()
            with torch.no_grad(): val = lambda sn: (lambda l: (torch.softmax(8. * torch.sigmoid(l) * 2, -1) * torch.where(sn[..., None], I, torch.zeros_like(I)).reshape(B, -1)).sum(-1))(torch.where(sn[..., None], net(x, sn, ks, zo)[0], torch.full_like(q, -1e4)).reshape(B, -1)); G = val(s2) - val(seen)
            net.train(); lg = (F.smooth_l1_loss(g.gather(1, z[:, None])[:, 0], 5 * G, reduction='none', beta=.5) * w * ok).sum() / (w * ok).sum().clamp_min(1e-6)
        loss = l1 + a.lam * l2 + a.wi * li + a.wj * lj + a.wg * lg; opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step() if torch.isfinite(gn) else None; sch.step(); tl += [float(v.detach()) for v in (l1, l2, li, lj)]
        if (st + 1) % (a.steps // a.evals) == 0: hist.append(dict(step=st + 1, sec=round(time.time() - t0), loss=(tl / (a.steps // a.evals)).round(4).tolist(), **summary(score(net, E, roll=a.roll.split(',') if a.roll != 'none' else ()), E))); tl[:] = 0; net.train(); print(json.dumps(hist[-1]), flush=True) if verbose else None
    return net, hist


def zs(a): return [float(z) for z in a.zset.split(',')] if a.zset else None


def parser():
    ap = argparse.ArgumentParser(); ap.add_argument('S'); ap.add_argument('reader'); ap.add_argument('name')
    for k, v in dict(tr=0, seed=0, steps=1500, evals=1, bs=64, d=128, layers=3, resid=1, indep=0, over=0, nim=0).items(): ap.add_argument('--' + k, type=int, default=v)
    for k, v in dict(lr=5e-4, drop=.1, lam=1., wi=.5, wj=.3, wg=0., gauge=0., bal=0., temp=4., fitpow=2., frac=.3).items(): ap.add_argument('--' + k, type=float, default=v)
    ap.add_argument('--roll', default='imagine'); ap.add_argument('--zset', default=''); ap.add_argument('--sets', default='spelke_dev,coco_dev,davis_train'); return ap


if __name__ == '__main__':
    a = parser().parse_args(); torch.cuda.set_per_process_memory_fraction(a.frac) if dev == 'cuda' else torch.set_num_threads(int(os.environ.get('NT', 12))); E = {st: loadset(a.S, st, a.reader, zs(a)) for st in a.sets.split(',')}; net, hist = train(a.S, a.reader, a, E); torch.save(dict(sd=net.state_dict(), args=vars(a), hist=hist, npar=sum(p.numel() for p in net.parameters())), f'{a.S}/r4/out/{a.name}.pt'); print(a.name, 'params', sum(p.numel() for p in net.parameters()), 'peak GiB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == 'cuda' else 0)
