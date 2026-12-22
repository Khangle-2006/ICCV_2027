"""Stage 2 of round 5: one process reads the training pokes and the dev sets at four zooms with a frozen stage-1 reader (everything stays on the
GPU), then trains the cross-look layers; several variants on the same readings.
usage: stage9.py S READER SEED OUT "name:key=val,..." ...     env N (training images, default 6000), KEEP=1 saves the dev readings as dev_OUT.pt, DEVF=dev_NAME reuses them, SAVE=1 saves the training readings"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time, json, math; S = sys.argv[1]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, nets9 as n9, reader9, aug9, dev9, gh
dev = 'cuda'; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.6'))); DEV = tuple(q for q in os.environ.get('DEVSETS', 'spelke_dev,coco_dev,davis_train').split(',') if q); ZO = (1., 1.5, 2., 3.); OUT = BIG + '/out'


def look_iou(gr, l): i = gr.prefix(l['wm']); return (i / (gr.prefix(l['w']) + l['tot'][..., None] - i).clamp_min(1e-6)).clamp(0, 1)


@torch.no_grad()
def train_readings(R, seed, N, B=12, P=4, parts='p0,p1,p2,p3,p4,p5'):
    torch.manual_seed(1000 + seed); np.random.seed(1000 + seed); bb = R.bb
    class Two:                                                                                     # the batches want one feature map: keep (u, f) together
        ps = bb.ps
        def __call__(s, x): return bb(x)
    D = aug9.Aug8(S, parts.split(','), bb=Two(), sharp=bool(int(os.environ.get('SHARP', 0))), maxclips=int(os.environ.get('MAXCLIPS', 0)) or None); D.twin = float(os.environ.get('TWIN', 0)); D.detail = float(os.environ.get('DETAIL', 0)); O = {}; t0 = time.time()
    for it in range(N // B):
        L, w, nb = D.batch8(B, P); r = [R.read(*l['u'], l['T'], l['T'], l['pk'], l['edge']) for l in L]; keep = (w > 0).reshape(-1); d = {k: torch.stack([x[k] for _, x in r], 2) for k in ('z', 'q', 'w')}; d.update(iou=torch.stack([look_iou(g, l) for (g, _), l in zip(r, L)], 2), tok=torch.stack([l['tot'] for l in L], 2), live=torch.stack([(g.one_hot().sum(-1) > 0) for g, _ in r], 2))
        for k, v in d.items(): v = v.reshape(B * P, *v.shape[2:])[keep]; O.setdefault(k, []).append(v if v.dtype == torch.bool else v.half())
        O.setdefault('nb', []).append(np.repeat(nb, P)[keep.cpu().numpy()])
        if it == 20: print(f'   readings: {(time.time() - t0) / 21 * (N // B):.0f}s expected', flush=True)
    O = {k: (torch.cat(v) if k != 'nb' else np.concatenate(v)) for k, v in O.items()}; O['ks'] = torch.stack([g.ks for g, _ in r]); O['zoom'] = torch.tensor([float(l['zoom']) for l in L], device=dev); return O


@torch.no_grad()
def dev_readings(R, st):
    E = dev9.Dev(S, st, zooms=ZO); O = {k: None for k in ('z', 'q', 'w', 'iou')}; ks = []
    for l in range(len(ZO)):
        hold = {}
        def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
            gr, x = R.read(u, f, g1, g2, pk, ed); it = torch.stack([gr.prefix(cov[:, :, t]) for t in range(cov.shape[2])], 2); x['iou'] = it / (gr.ks + tot[..., None] - it); ok = ix >= 0; i = ix[ok]; hold['ks'] = gr.ks
            for k in O:
                v = x[k][ok]
                if O[k] is None: O[k] = torch.zeros(E.n, len(ZO), *v.shape[1:], device=dev, dtype=torch.float16 if k != 'iou' else torch.float32)
                O[k][i, l] = v.to(O[k].dtype)
        E.run(l, R.bb, fn); ks.append(hold['ks'])
    return dict(O, ks=torch.stack(ks), zoom=torch.tensor(E.zoom, device=dev).float(), group=E.group)


def lam(ks): k = ks.float(); return torch.minimum(k[:, :, None], k[:, None]) / torch.maximum(k[:, :, None], k[:, None])


@torch.no_grad()
def unmix(q, ks, it=300, bs=8192):
    """curves q (N, L, K) -> p >= 0 with q = p Lam (multiplicative updates)"""
    Lm = lam(ks); n = Lm.sum(1); out = []
    for a in range(0, len(q), bs):
        y = q[a:a + bs].float(); p = torch.full_like(y, 1 / y.shape[-1]) * (torch.diff(ks, dim=1, prepend=torch.zeros_like(ks[:, :1])) > 0)[None]     # equal sizes: the first of them carries the mass
        for _ in range(it): p = p * torch.einsum('blk,lkm->blm', y / torch.einsum('blk,lkm->blm', p, Lm).clamp_min(1e-6), Lm) / n
        s_ = p.sum(-1, keepdim=True); out.append((p / s_.clamp_min(1)).half())
    return torch.cat(out)


class Across(nn.Module):
    """Layers that look across looks. Tokens are (look, stop); a look that was not taken is a mask token that knows only its zoom and size and
    attends to the looks taken and to its own chain. Output: value of every stop of every look, taken or imagined."""
    def __init__(s, d=128, layers=3, heads=4, drop=.1, din=128, own=1, twoheads=1, bel=0, imag=0):
        super().__init__(); s.st = nn.Linear(din, d); s.win = nn.Linear(9, d); s.own = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d)) if own else None; s.geo = nn.Sequential(nn.Linear(11, d), nn.GELU(), nn.Linear(d, d)); s.mask = nn.Parameter(torch.zeros(d)); s.n, s.no = nn.LayerNorm(d), nn.LayerNorm(d); s.tr = gh.tower(d, heads, layers, drop); [setattr(l, 'activation_relu_or_gelu', 0) for l in s.tr.layers]; s.heads = heads
        s.q = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)); nn.init.normal_(s.q[-1].weight, std=.02); nn.init.zeros_(s.q[-1].bias); s.qi = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)) if twoheads else None; s.none = nn.Linear(d, 1) if bel else None; s.bel = bel; s.ans = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)) if imag else None

    def forward(s, x, seen, ks, zoom):
        B, L, K, _ = x['z'].shape; lk = ks.float().log()[None].expand(B, L, K); lz = zoom.float().log2()[None, :, None].expand(B, L, K); la = lk - 2 * math.log(2) * lz; w = la[..., None] * torch.arange(1, 5, device=dev) * .45; g = s.geo(torch.cat([w.sin(), w.cos(), (la / 3 - 1)[..., None], (lk / 3 - 1)[..., None], lz[..., None]], -1)); v = seen[..., None, None].float(); h = s.st(x['z']) + s.win(x['w'])
        if s.own is not None: h = h + s.own(torch.stack([x['q'] / 2, torch.sigmoid(x['q']), (x['q'] - x['q'].amax(-1, keepdim=True)) / 2], -1))
        h = s.n(v * h + (1 - v) * s.mask + g).reshape(B, L * K, -1); lid = torch.arange(L, device=dev).repeat_interleave(K); al = seen[:, lid][:, None] | (lid[None] == lid[:, None])[None]; bias = torch.zeros(al.shape, device=dev).masked_fill(~al, float('-inf')).repeat_interleave(s.heads, 0); h = s.no(s.tr(h, mask=bias)).reshape(B, L, K, -1)
        if s.none is not None:                                                                     # one belief: where the thing ends, or (last entry) nowhere in this look's chain; values are Lam p
            o = s.q(h)[..., 0]; live = torch.diff(ks, dim=1, prepend=torch.zeros_like(ks[:, :1])) > 0
            if 'p' in x: o = o + v[..., 0] * (x['p'].clamp_min(1e-4).log() if s.bel == 1 else 4 * x['q'])                  # 2: start from the soft choice, which is smooth
            o = torch.cat([o.masked_fill(~live[None], -1e4), s.none(h.mean(2)) + (v[..., 0] * (1 - x['p'].sum(-1, keepdim=True)).clamp_min(1e-2).log() if 'p' in x and s.bel == 1 else 0)], -1); s.logp = torch.log_softmax(o, -1); return torch.einsum('blk,lkm->blm', s.logp[..., :-1].exp(), lam(ks)).clamp(1e-5, 1 - 1e-5).logit()
        q = s.q(h)[..., 0] + x['q']
        if s.ans is not None: return torch.where(seen[..., None], q, s.ans(h.mean(2)).expand(-1, -1, K))          # a look that was not taken: one number, how good the answer will be once it is there
        return torch.where(seen[..., None], q, (s.qi or s.q)(h)[..., 0])


def balance(D, cap=8.):
    """flatten the size distribution separately for whole frames and mosaics"""
    A = D['tok'][:, int((D['zoom'] - 1).abs().argmin())].float().cpu().numpy(); b = np.digitize(A, [4, 8, 16, 32, 64, 128]); w = np.ones(len(A), np.float32)
    for m in (1, 2, 4): j = D['nb'] == m; c = np.bincount(b[j], minlength=7) / max(j.sum(), 1); v = np.minimum(1 / np.maximum(c, 1e-6) / 7, cap); w[j] = v[b[j]]; w[j] /= w[j].mean()
    return torch.from_numpy(w).to(dev)


@torch.no_grad()
def evaluate(net, E, keep=False):
    net.eval(); o = {}; P = {}
    for st, d in E.items():
        n = len(d['q']); q = torch.cat([net({k: d[k][a:a + 128].float() for k in ('z', 'q', 'w', 'p') if k in d}, torch.ones(min(128, n - a), len(d['zoom']), dtype=torch.bool, device=dev), d['ks'], d['zoom']) for a in range(0, n, 128)]).reshape(n, -1); I = d['iou'].transpose(1, 2).reshape(n, d['iou'].shape[2], -1); b = q.argmax(1); r = I.gather(2, b[:, None, None].expand(-1, I.shape[1], 1))[..., 0]; o[st] = [round(float(v), 4) for v in r.mean(0)]; P[st] = (q, r)
    net.train(); return (o, P) if keep else o


def promised(net, x, q, I, lv, seen, ks, zo, w):
    """what a look is worth: the IoU of the answer that the network itself gives once one more look is there, compared with what it promised"""
    B, L, K = q.shape; l = (torch.rand(B, L, device=dev) - 9 * seen.float()).argmax(1); g = torch.arange(B, device=dev); some = ~seen[g, l]; more = seen.clone(); more[g, l] = True
    with torch.no_grad(): net.eval(); v = net(x, more, ks, zo).masked_fill(~more[..., None] | (lv < .5), -1e4).reshape(B, -1); y = I.reshape(B, -1)[g, v.argmax(1)]; net.train()
    return (F.binary_cross_entropy_with_logits(q[g, l, 0], y, reduction='none') * w * some).sum() / w.sum()


def train(D, E, cfg, seed):
    a = dict(lam=1., temp=4., steps=1000, layers=3, wi=.5, loss='bce', lr=5e-4, bs=64, drop=.1, own=1, two=1, d=128, fitpow=2., wpred=0, reg=0., bel=0, ce=0., val=1., res=1, imag=0); a.update(cfg); torch.manual_seed(seed); n = len(D['q']) if 'hold' not in D else D['hold']; net = Across(int(a['d']), int(a['layers']), drop=a['drop'], din=D['z'].shape[-1], own=int(a['own']), twoheads=int(a['two']), bel=int(a['bel']), imag=int(a['imag'])).to(dev)
    if not int(a['steps']): nn.init.zeros_(net.q[-1].weight); return net, a, 0.                           # no training: every look keeps the values of the reader
    ks, zo = D['ks'], D['zoom']; live = n9.live_stops(ks); L, K = D['q'].shape[1:]; par = list(net.parameters()); opt = torch.optim.AdamW(par, lr=a['lr'], weight_decay=.05); T = int(a['steps']); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a['lr'], total_steps=T, pct_start=.1); wb = balance(D); W = D['iou'].amax((1, 2)).float() ** a['fitpow'] * wb; t0 = time.time(); net.train()
    for st in range(T):
        j = torch.randperm(n, device=dev)[:int(a['bs'])]; x = {k: D[k][j].float() for k in ('z', 'q', 'w') + (('p',) if a['bel'] and a['res'] else ())}; I = D['iou'][j].float().clamp(0, 1); lv = D['live'][j].float(); w = W[j]; B = len(j); r = torch.rand(B, L, device=dev); k = torch.randint(1, L + 1, (B, 1), device=dev); seen = r.argsort(1).argsort(1) < k; q = net(x, seen, ks, zo); sn = seen.float()
        if a['loss'] == 'bce': b = ((F.binary_cross_entropy_with_logits(q, I, reduction='none') + (I * I.clamp(1e-6, 1).log() + (1 - I) * (1 - I).clamp(1e-6, 1).log())) * lv).sum(-1) / lv.sum(-1).clamp_min(1)
        elif a['loss'] != 'belief': b = n9.region_loss(q, I, ks, live)
        if a['loss'] == 'belief':                                                                   # log score of the belief (ce) and / or cross entropy of the values it implies (val); a poke weighs the same for every look and stop
            tp = D['pt'][j].float(); tn = (1 - tp.sum(-1)).clamp_min(0); ce = -(tp * net.logp[..., :-1].clamp_min(-30)).sum(-1) - tn * net.logp[..., -1]; e = ((F.binary_cross_entropy_with_logits(q, I, reduction='none') + (I * I.clamp(1e-6, 1).log() + (1 - I) * (1 - I).clamp(1e-6, 1).log())) * lv).sum(-1) / lv.sum(-1).clamp_min(1); fl = a['ce'] * ce + a['val'] * e; un = 1 - sn
            loss = (((fl * sn).sum(1) / sn.sum(1) + a['wi'] * (fl * un).sum(1) / un.sum(1).clamp_min(1)) * w).sum() / w.sum()
            if a['reg'] > 0: qs = torch.where(seen[..., None], q, torch.full_like(q, -1e4)).reshape(B, -1); Is = torch.where(seen[..., None], I, torch.zeros_like(I)).reshape(B, -1); loss = loss + a['reg'] * ((Is.max(-1)[0] - (torch.softmax(a['temp'] * qs, -1) * Is).sum(-1)) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step() if torch.isfinite(gn) else None; sch.step(); continue
        if a['loss'] == 'focus':                                                                    # every weight depends on the prediction only, so the minimiser is still the expected IoU (see the paper)
            e = (F.binary_cross_entropy_with_logits(q, I, reduction='none') + (I * I.clamp(1e-6, 1).log() + (1 - I) * (1 - I).clamp(1e-6, 1).log())) * lv; qd = q.detach() - 1e4 * (1 - lv)
            ps = torch.softmax(a['temp'] * (qd - 1e4 * (1 - sn)[..., None]).reshape(B, -1), -1).reshape(B, L, K); pu = torch.softmax(a['temp'] * qd, -1); fl = e.sum(-1) / lv.sum(-1).clamp_min(1)
            if a['wpred']: w = wb[j] * torch.sigmoid(qd - 1e4 * (1 - sn)[..., None]).reshape(B, -1).amax(1) ** a['fitpow']
            l1 = (((fl * sn).sum(1) / sn.sum(1) + a['lam'] * (ps * e).sum((1, 2))) * w).sum() / w.sum(); un = 1 - sn; li = (((fl + a['lam'] * (pu * e).sum(-1)) * un).sum(1) / un.sum(1).clamp_min(1) * w).sum() / w.sum() if not a['imag'] else promised(net, x, q, I, lv, seen, ks, zo, w); loss = l1 + a['wi'] * li
            if a['reg'] > 0: qs = torch.where(seen[..., None], q, torch.full_like(q, -1e4)).reshape(B, -1); Is = torch.where(seen[..., None], I, torch.zeros_like(I)).reshape(B, -1); loss = loss + a['reg'] * ((Is.max(-1)[0] - (torch.softmax(a['temp'] * qs, -1) * Is).sum(-1)) * w).sum() / w.sum()      # bias of the value at the top: temp * reg / lam times its advantage over the soft choice
            opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step() if torch.isfinite(gn) else None; sch.step(); continue
        nm = lambda m: ((b * m).sum(1) / m.sum(1).clamp_min(1) * w).sum() / w.sum(); l1, li = nm(sn), nm(1 - sn); qs = torch.where(seen[..., None], q, torch.full_like(q, -1e4)).reshape(B, -1); Is = torch.where(seen[..., None], I, torch.zeros_like(I)).reshape(B, -1); l2 = ((Is.max(-1)[0] - (torch.softmax(a['temp'] * qs, -1) * Is).sum(-1)) * w).sum() / w.sum()
        loss = l1 + a['lam'] * l2 + a['wi'] * li; opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step() if torch.isfinite(gn) else None; sch.step()
    return net, a, time.time() - t0


@torch.no_grad()
def calibration(net, D):
    """pokes of held-out clips: mean predicted value and mean true soft IoU of the chosen stop, the best stop, and the same for a look that is only imagined"""
    net.eval(); h = D['hold']; n = len(D['q']) - h; o = []; L, K = D['q'].shape[1:]
    for a in range(h, len(D['q']), 256):
        x = {k: D[k][a:a + 256].float() for k in ('z', 'q', 'w', 'p') if k in D}; I = D['iou'][a:a + 256].float(); lv = D['live'][a:a + 256]; m = len(I); al = torch.ones(m, L, dtype=torch.bool, device=dev); q = net(x, al, D['ks'], D['zoom']).masked_fill(~lv, -1e4).reshape(m, -1); b = q.argmax(1); g = torch.arange(m, device=dev); one = al.clone(); one[:, 1:] = False; qi = net(x, one, D['ks'], D['zoom']).masked_fill(~lv, -1e4)[:, 2]; bi = qi.argmax(1)
        o.append(torch.stack([torch.sigmoid(q[g, b]), I.reshape(m, -1)[g, b], I.amax((1, 2)), torch.sigmoid(qi[g, bi]), I[g, 2, bi], I[:, 2].amax(1)], 1))
    net.train(); return [round(float(v), 3) for v in torch.cat(o).mean(0)]


if __name__ == '__main__':
    rd, seed, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]; t0 = time.time(); R = reader9.Read(S, rd); df = os.environ.get('DEVF'); E = {st: {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()} for st, d in torch.load(f'{OUT}/{df}.pt', map_location='cpu', weights_only=False).items()} if df else {st: dev_readings(R, st) for st in DEV}; I = {}
    for st, d in E.items():
        n = len(d['q']); i = d['iou'][:, :, 0]; one = i[:, 0].gather(1, d['q'][:, 0].float().argmax(-1, keepdim=True)).mean().item(); qq = (d['q'].float() - 100 * (d['w'][..., -1] > 0)).reshape(n, -1).argmax(1); I[st] = [round(one, 4), round(i.reshape(n, -1).gather(1, qq[:, None]).mean().item(), 4), round(i.amax((1, 2)).mean().item(), 4)]
    print(rd, 'dev read', f'{time.time() - t0:.0f}s', '| one look / four looks judged separately / best region:', I, flush=True)
    if os.environ.get('KEEP'): torch.save({st: {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in d.items()} for st, d in E.items()}, f'{OUT}/dev_{out}.pt')
    cf = f"{OUT}/read_{rd}_{seed}{os.environ.get('CT', '')}.pt"
    if os.path.exists(cf): D = torch.load(cf, map_location=dev, weights_only=False)
    else: D = train_readings(R, seed, int(os.environ.get('N', 6000)), parts=os.environ.get('PARTS', 'p0,p1,p2,p3,p4,p5')); D['hold'] = int(len(D['q']) * .95); os.environ.get('SAVE') and torch.save(D, cf)
    print(len(D['q']), 'training pokes', f'{time.time() - t0:.0f}s', flush=True); del R; torch.cuda.empty_cache(); res = {}; from engine9 import legible; curve = legible(D['tok'].cpu(), D['iou'].float().amax(2).cpu()).tolist(); print('a chain holds a thing of 1.3 .. 930 tokens with IoU', [round(100 * x, 1) for x in curve], flush=True)
    if any('bel=' in s for s in sys.argv[5:]):
        for d in [D, *E.values()]: d['p'] = unmix(torch.sigmoid(d['q'].float()), d['ks'])
        D['pt'] = unmix(D['iou'].float().clamp(0, 1), D['ks']); f = torch.einsum('blk,lkm->blm', D['pt'][:4096].float(), lam(D['ks'])); print('beliefs ready; true curves of training pokes are fitted with mean error', round(float((f - D['iou'][:4096].float().clamp(0, 1)).abs().mean()), 4), 'mass', round(float(D['pt'][:4096].sum(-1).float().mean()), 2), f'{time.time() - t0:.0f}s', flush=True)
    for s in sys.argv[5:]:
        nm, c = s.split(':'); c = {k: (v if k == 'loss' else float(v)) for k, v in (q.split('=') for q in c.split(',') if q)}; net, a, t = train(D, E, c, int(c.pop('seed', seed))); o = evaluate(net, E); res[nm] = o; cal = calibration(net, D); print(f'{out} {nm:12s}', 'held-out motion: predicted/true/best', cal, '|', ' '.join(f'{k.split("_")[0]} {v}' for k, v in o.items()), f'{t:.0f}s params {sum(p.numel() for p in net.parameters())}', flush=True); torch.save(dict(sd=net.state_dict(), args=a, reader=rd, dev=o, cal=cal, seed=seed, legible=curve), f'{OUT}/{out}_{nm}.pt')
    json.dump(dict(reader=I, stage2=res), open(f'{OUT}/{out}.json', 'w'))
