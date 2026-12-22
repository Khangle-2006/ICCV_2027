"""Stage 1 of round 5: springs and reader of one look, from raw clips with motion labels only, for any frozen backbone. Several variants are
trained side by side on the same batches (the frozen tokens are computed once), so they are compared fairly and cheaply.
usage: train9.py S "name:key=val,key=val" ... [--backbone .. --extra 5+8 --steps .. --seed ..]     variant keys: see VAR"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time, json, argparse; S = sys.argv[1]; sys.path.insert(0, HERE)
import numpy as np, torch, torch.nn.functional as F, aug9, backbones, nets9 as n9, nets4, gh, dev9
VAR = dict(extra=0, share=0, clicks=0, cp=.75, loss='bce', beta=10., rho=.01, d=128, trunk=2, layers=3, drop=.1, lam=1., wo=1., fitpow=2., pen=.02, lr=1e-3, K=56, shuffle=0, gamma=.5, tau=.05, curves=1, content=1, fix=0, px=0, bars=0, bel=0, ce=0., peek=0)
ap = argparse.ArgumentParser(); A = ap.add_argument; A('variants', nargs='+')
for k, v in dict(backbone='dinov2_s', extra='', data='p0,p1,p2,p3,p4,p5', sets='spelke_dev,coco_dev,davis_train').items(): A('--' + k, default=v)
for k, v in dict(steps=2400, bs=12, P=8, seed=0, shuffle=0, maxclips=0, ev=400, sharp=0).items(): A('--' + k, type=int, default=v)
for k, v in dict(frac=.6, mosaic=.5, zmax=2.5, zmin=.5, beta=10., detail=0., twin=0.).items(): A('--' + k, type=float, default=v)
a = ap.parse_args(sys.argv[2:]); dev = 'cuda'; OUT = BIG + '/out'; torch.cuda.set_per_process_memory_fraction(a.frac); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(2); t0 = time.time()
bb = backbones.Tokens(S, a.backbone, extra=[int(v) for v in a.extra.split('+') if v], px='px=1' in ' '.join(a.variants) or 'bars=1' in ' '.join(a.variants)).to(dev); D = aug9.Aug(S, a.data.split(','), shuffle=bool(a.shuffle), maxclips=a.maxclips or None, bb=bb, sharp=bool(a.sharp)); D.detail, D.twin = a.detail, a.twin; print(f'{a.backbone} seed {a.seed}: clips {D.nclips}, anchors {len(D.all)}, with motion {len(D.mov)}; load {time.time() - t0:.0f}s', flush=True)


class Variant:
    def __init__(s, spec):
        s.name, c = spec.split(':'); v = s.v = dict(VAR, beta=a.beta); [v.__setitem__(k, type(VAR[k])(x)) for k, x in (q.split('=') for q in c.split(',') if q)]; s.din = bb.dim * (1 + (len(bb.extra) if v['extra'] else 0)) + (backbones.NPX if v['px'] else 0); kw = dict(d=v['d'], trunk=v['trunk'], din=s.din); torch.manual_seed(a.seed)
        s.halt = n9.Reader(clicks=v['clicks'] > 0, second=v['loss'] == 'pr', use=(v['curves'], v['content']), bars=bool(v['bars']), belief=bool(v['bel']), peek=v['peek'], layers=v['layers'], content=True, causal=True, jepa=0, latin=False, drop=v['drop'], **kw).to(dev); s.order = n9.Springs(rho=v['rho'], beta=v['beta'], **kw).to(dev); torch.nn.init.normal_(s.order.e.weight[:-2], std=.02)
        if v['share']: s.order.trunk = torch.nn.Identity()
        s.nets = [s.halt, s.order]; [torch.nn.init.zeros_(s.order.e.weight) for _ in range(int(v['fix']))]; s.par = [p for m in s.nets[:1 if v['fix'] else 2] for p in m.parameters()]; s.opt = torch.optim.AdamW(s.par, lr=v['lr'], weight_decay=.05); s.sch = torch.optim.lr_scheduler.OneCycleLR(s.opt, v['lr'], total_steps=a.steps, pct_start=.1); s.hist = []; s.tl = torch.zeros(5, device=dev); [m.train() for m in s.nets]

    def save(s): torch.save(dict(sd=[m.state_dict() for m in s.nets], args={**s.v, **vars(a), 'beta': s.v['beta'], 'extra': a.extra if s.v['extra'] else '', 'variant': s.name}, hist=s.hist, npar=sum(p.numel() for p in s.par), clips=D.nclips), f'{OUT}/{s.name}_s{a.seed}.pt')
    def take(s, f):
        """layers | pixels | contours: without earlier layers the pixels are not next to the last layer"""
        if not bb.px: return f[..., :s.din]
        n = bb.din if s.v['extra'] else bb.dim; return torch.cat([f[..., :n], f[..., bb.din:bb.din + (backbones.NPX if s.v['px'] else 0)], f[..., -2:]], -1)

    def springs(s, u, f, g1, g2): h = s.halt.trunk(f, g1, g2) if s.v['share'] else None; W, rho, pen = s.order(u, g1, g2, f=f, h=h); return W, rho, pen, h

    def step(s, u, f, pk, llr, w0, st):
        v = s.v; f = s.take(f); W, rho, pen, h = s.springs(u, f, 32, 32); ck = None
        if v['clicks'] and st >= .25 * a.steps:
            n = int(np.random.randint(1, v['clicks'] + 1)) if np.random.rand() < v['cp'] else 0                 # further clicks in a share cp of the steps
            if n: ck = more_clicks(s, W.detach(), rho.detach(), u, f, None if h is None else h.detach(), pk, llr, n)
        R = n9.respond(W, rho, pk) if ck is None else n9.respond_clicks(W, rho, *ck, v['gamma']); gr = n9.Grown(u, 32, 32, pk, W.detach(), R.detach(), f=f, K=v['K'], **({} if ck is None else dict(idx=ck[0], sign=ck[1], valid=ck[2]))); iou = gh.prefix_iou(gr, llr); w = w0 * iou.max(-1)[0] ** v['fitpow']; lo = v['wo'] * nets4.order_loss(R, llr, gr.ks, gr.order, iou, w, 2.0); q = s.halt(gr, h=h)[0]; l1, l2 = gh.value_loss(q, iou, w)
        if v['loss'] == 'focus':                                                                    # weights depend on the prediction only: the minimiser of the value is still the expected IoU
            qd = q.detach(); lv = n9.live_stops(gr.ks).float(); e = F.binary_cross_entropy_with_logits(q, iou.clamp(0, 1), reduction='none') * lv; w = w0 * torch.sigmoid(qd).amax(-1) ** v['fitpow']; b = e.sum(-1) / lv.sum(-1) + v['lam'] * (torch.softmax(4 * qd - 1e4 * (1 - lv), -1) * e).sum(-1); l1, l2 = (b * w).sum() / w.sum().clamp_min(1e-6), l2.detach() * 0 + ((iou.amax(-1) - iou.gather(-1, qd.argmax(-1, keepdim=True))[..., 0]) * w).sum().detach() / w.sum().clamp_min(1e-6)
        if v['ce'] > 0: tp = n9.unmix(iou.detach().clamp(0, 1), gr.ks, 100); lp = s.halt.logp; c = -(tp * lp[..., :-1].clamp_min(-30)).sum(-1) - (1 - tp.sum(-1)).clamp_min(0) * lp[..., -1]; l1 = l1 + v['ce'] * (c * w).sum() / w.sum().clamp_min(1e-6)      # log score of the belief
        if v['loss'] == 'region': l1 = (n9.region_loss(q, iou, gr.ks, n9.live_stops(gr.ks)) * w).sum() / w.sum().clamp_min(1e-6) * .25
        if v['loss'] == 'cut': t_ = torch.softmax(iou / v['tau'], -1); l1 = (-(t_ * torch.log_softmax(q, -1)).sum(-1) * w).sum() / w.sum().clamp_min(1e-6)                        # a distribution over the cuts that favours cuts of high IoU
        if v['loss'] == 'pr': m_, c_ = gh.soft(llr); i_ = gr.prefix(c_ * m_); ap_, ar_ = i_ / gr.prefix(c_).clamp_min(1e-6), i_ / (c_ * m_).sum(-1, keepdim=True).clamp_min(1e-6); bc = lambda x, y: F.binary_cross_entropy_with_logits(x, y.clamp(0, 1), reduction='none').mean(-1); l1 = ((bc(s.halt.two[0], ap_) + bc(s.halt.two[1], ar_)) * w).sum() / w.sum().clamp_min(1e-6)
        if v['loss'] == 'reg': l1 = l1 * 0.
        loss = l1 + v['lam'] * l2 + lo + v['pen'] * pen; s.opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(s.par, 1.0); s.opt.step() if torch.isfinite(gn) else print(s.name, 'skipped step', st, flush=True); s.sch.step(); s.tl += torch.stack([l1, l2, lo, pen, (iou.max(-1)[0] * w0).sum() / w0.sum().clamp_min(1)]).detach()


@torch.no_grad()
def more_clicks(s, W, rho, u, f, h, pk, llr, n):
    """simulated corrections: n times, click the innermost token of the larger error between the reader's own answer and the moving thing"""
    B, P = pk.shape; N = 1024; C = 1 + n; idx = pk[..., None].expand(-1, -1, C).clone(); sg = torch.ones(B, P, C, device=dev); va = torch.zeros(B, P, C, dtype=torch.bool, device=dev); va[..., 0] = True; X = [n9.green(W, rho, pk)]; blur = lambda m: F.avg_pool2d(F.avg_pool2d(m.reshape(B * P, 1, 32, 32), 3, 1, 1), 3, 1, 1).reshape(B, P, N) + 1e-3 * m; sure = llr.abs() > 2; T = llr > 0; s.halt.eval()
    for k in range(1, C):
        j = idx[..., :k]; R = n9.superpose(torch.stack(X, -1).reshape(B, N, P * k), j, sg[..., :k], va[..., :k], s.v['gamma']); gr = n9.Grown(u, 32, 32, pk, W, R, f=f, K=s.v['K'], idx=j, sign=sg[..., :k], valid=va[..., :k]); b = s.halt(gr, h=h)[0].argmax(-1); G = gr.rank < gr.ks[b][..., None]; taken = torch.zeros(B, P, N, device=dev).scatter_(2, j, 1.) > 0; fn, fp = (T & ~G & sure & ~taken).float(), (~T & G & sure & ~taken).float(); a1, a2 = blur(fn).max(-1), blur(fp).max(-1); pos = a1[0] > a2[0]; new = torch.where(pos, a1[1], a2[1]); ok = torch.maximum(a1[0], a2[0]) > .05; idx[..., k] = torch.where(ok, new, pk); sg[..., k] = pos.float(); va[..., k] = ok; X.append(n9.green(W, rho, idx[..., k]))
    s.halt.train(); return idx, sg, va


@torch.no_grad()
def evaluate():
    """one look (zoom 1): the region the reader picks, and the best region of the chain, for every variant"""
    for s in V: [m.eval() for m in s.nets]; s.o = {}
    for st in filter(None, a.sets.split(',')):          # --sets '' trains without the development sets
        E = dev9.Dev(S, st, zooms=(1.,), mx=a.ev); r = np.zeros((len(V), E.n, 2), np.float32)
        def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
            for i, s in enumerate(V): f_ = s.take(f); W, rho, _, h = s.springs(u, f_, g1, g2); gr = n9.Grown(u, g1, g2, pk, W, n9.respond(W, rho, pk), f=f_, K=s.v['K']); q = s.halt(gr, h=h)[0]; it = gr.prefix(cov[:, :, 0]); v = it / (gr.ks + tot[:, :, :1] - it); ok = ix >= 0; r[i, ix[ok].cpu().numpy()] = torch.stack([v.gather(2, q.argmax(-1, keepdim=True))[..., 0], v.amax(-1)], -1)[ok].cpu().numpy()
        E.run(0, bb, fn, bs=16)
        for s, x in zip(V, r): s.o[st] = x.mean(0).round(4).tolist()
    for s in V: [m.train() for m in s.nets]


V = [Variant(q) for q in a.variants]; every = max(a.steps // 3, 1); torch.manual_seed(a.seed); np.random.seed(a.seed)
for st in range(a.steps):
    (tok, y, v, pw, tid, _) = D.batch(a.bs, a.mosaic, a.zmax, a.zmin); u, f = tok; has = (pw.sum(1) > 0).float(); pk = torch.multinomial(pw + 1e-12, a.P, replacement=True)
    with torch.no_grad(): llr, on = gh.evidence(y, v, pk); llr = torch.where(tid[:, None] == tid.gather(1, pk)[..., None], llr, torch.full_like(llr, -6.0)); llr = gh.connect(llr, pk, 32, 32); w0 = on.float() * has[:, None]
    for s in V: s.step(u, f, pk, llr, w0, st)
    if st == 20: print(f'{(time.time() - t0):.0f}s at step 20, peak GiB {torch.cuda.max_memory_allocated() / 2 ** 30:.1f}', flush=True)
    if (st + 1) % every == 0:
        if st + 1 == a.steps or a.ev < 0: evaluate()
        for s in V: s.hist.append(dict(step=st + 1, sec=round(time.time() - t0), **dict(zip(('value', 'regret', 'order', 'pen', 'best'), (s.tl / every).cpu().numpy().round(4).tolist())), **getattr(s, 'o', {}))); s.tl[:] = 0; s.save(); print(f'{s.name:12s}', json.dumps(s.hist[-1]), flush=True)
print('done', {s.name: sum(p.numel() for p in s.par) for s in V}, 'peak GiB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), f'{time.time() - t0:.0f}s', flush=True)
