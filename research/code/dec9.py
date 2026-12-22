"""Control without growth: the usual promptable design (poke-conditioned mask decoder with several masks and a predicted-IoU head, trained with the best-mask
loss), on exactly the same frozen tokens, clips, looks and motion labels, with as many learned parameters as our model.
usage: dec9.py S NAME --backbone dinov3_sp --multi 3 ...      (NAME.pt and NAME.json are written to OUT)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, time, json, math, argparse; S, NAME = sys.argv[1:3]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, aug9, backbones, dev9, gh
OUT = BIG + '/out'; dev = 'cuda'; ZO = (1., 1.5, 2., 3.)


class Dec(nn.Module):
    def __init__(s, din, d=128, trunk=2, layers=3, multi=3, drop=0.1):
        super().__init__(); s.multi = multi; s.trunk = gh.Trunk(din, d, trunk); s.pk = nn.Linear(d, d); s.mix = nn.Linear(d, d); s.f = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d)); s.n = nn.LayerNorm(d); s.tr = gh.tower(d, 4, layers, drop); s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, multi)); s.zo = nn.Linear(3, d); s.iou = nn.Sequential(nn.Linear(2 * d + 6 + multi, d), nn.GELU(), nn.Linear(d, 1))

    def forward(s, u, f, g1, g2, pk, zoom, edge):
        """-> mask logits B,P,M,N ; IoU logits B,P,M"""
        B, P = pk.shape; h = s.trunk(f, g1, g2); N, d = h.shape[1:]; pos = gh.grid_pos(g1, g2, u.device); r = (pos[None, None] - pos[pk][:, :, None]) / 16; q = r.norm(dim=-1, keepdim=True); hp = h.gather(1, pk[..., None].expand(-1, -1, d)); up = u.gather(1, pk[..., None].expand(-1, -1, u.shape[-1])); e = torch.cat([r, q, torch.exp(-q * 4), torch.einsum('bnc,bpc->bpn', u, up)[..., None], (q < 1e-6).float()], -1); lz = math.log2(zoom)
        x = h[:, None] + s.mix(h[:, None] * s.pk(hp)[:, :, None]) + s.f(e) + s.zo(torch.tensor([lz, math.sin(lz), math.cos(lz)], device=u.device)); x = s.tr(s.n(x).reshape(B * P, N, d)).reshape(B, P, N, d); lo = s.o(x).transpose(2, 3); m = torch.sigmoid(lo.detach()); a = m.sum(-1).clamp_min(1); yy = torch.arange(N, device=u.device) // g2; xx = torch.arange(N, device=u.device) % g2; bd = torch.stack([yy == 0, yy == g1 - 1, xx == 0, xx == g2 - 1]).float(); cut = (torch.einsum('bpmn,cn->bpmc', (m > .5).float(), bd) > 0).float() * edge[:, :, None]
        z = torch.cat([torch.einsum('bpmn,bpnd->bpmd', m, x) / a[..., None], x.gather(2, pk[..., None, None].expand(-1, -1, 1, d)).expand(-1, -1, s.multi, -1), a.log()[..., None] / 3 - 1, torch.full_like(a, lz)[..., None], cut, torch.eye(s.multi, device=u.device).expand(B, P, -1, -1)], -1); return lo, s.iou(z)[..., 0]


def mask_loss(lo, llr):
    """soft cross entropy (by evidence) + soft Dice, per mask: lo B,P,M,N ; llr B,P,N -> B,P,M"""
    m = torch.sigmoid(llr); w = (2 * m - 1).abs()[:, :, None]; m = (m > .5).float()[:, :, None]; ce = (F.binary_cross_entropy_with_logits(lo, m.expand_as(lo), reduction='none') * w).sum(-1) / w.sum(-1).clamp_min(1); p = torch.sigmoid(lo); di = 1 - 2 * (p * m * w).sum(-1) / ((p * w).sum(-1) + (m * w).sum(-1)).clamp_min(1e-6); return ce + di


@torch.no_grad()
def evaluate(net, bb, sets):
    net.eval(); o = {}
    for st in sets:
        E = dev9.Dev(S, st, zooms=ZO); I = None
        for l in range(len(ZO)):
            def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
                nonlocal I, Q
                lo, q = net(u, f, g1, g2, pk, E.zoom[l], ed); M = (lo > 0).scatter(3, pk[..., None, None].expand(-1, -1, lo.shape[2], 1), True).float(); it = torch.einsum('bpmn,bptn->bpmt', M, cov); v = it / (M.sum(-1)[..., None] + tot[:, :, None] - it); ok = ix >= 0; i = ix[ok]
                if I is None: I = torch.zeros(E.n, len(ZO), *v.shape[2:], device=dev); Q = torch.zeros(E.n, len(ZO), v.shape[2], device=dev)
                I[i, l], Q[i, l] = v[ok], q[ok]
            if I is None: Q = None
            E.run(l, bb, fn)
        n, T = len(I), I.shape[-1]; b = Q.reshape(n, -1).argmax(1); v = I.reshape(n, -1, T)[torch.arange(n, device=dev), b]; b1 = Q[:, 0].argmax(1); o[st] = dict(chosen=v.mean(0).cpu().numpy().round(4).tolist(), one_look=round(I[torch.arange(n, device=dev), 0, b1, 0].mean().item(), 4), best=round(I[..., 0].amax((1, 2)).mean().item(), 4)); np.savez(f'{OUT}/{NAME}_{st}.npz', chosen=v.cpu().numpy())
    net.train(); return o


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument
    for k, v in dict(backbone='dinov3_sp', extra='', data='p0,p1,p2,p3,p4,p5', sets='spelke_dev,coco_dev,davis_train').items(): A('--' + k, default=v)
    for k, v in dict(steps=2400, bs=8, P=4, nl=2, seed=0, d=128, trunk=3, layers=5, multi=3, maxclips=0, sharp=0).items(): A('--' + k, type=int, default=v)
    for k, v in dict(lr=1e-3, drop=.1, frac=.4, twin=0., detail=0.).items(): A('--' + k, type=float, default=v)
    a = ap.parse_args(sys.argv[3:]); torch.cuda.set_per_process_memory_fraction(a.frac); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(2); t0 = time.time(); bb = backbones.Tokens(S, a.backbone, extra=[int(v) for v in a.extra.split('+') if v]).to(dev); D = aug9.Aug8(S, a.data.split(','), bb=bb, maxclips=a.maxclips or None, sharp=bool(a.sharp)); D.twin, D.detail = a.twin, a.detail; net = Dec(bb.din, a.d, a.trunk, a.layers, a.multi, a.drop).to(dev); par = list(net.parameters()); npar = sum(p.numel() for p in par); opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.1); print(NAME, 'learned parameters', npar, flush=True); cnt = torch.ones(5, 7, device=dev); tl = torch.zeros(2, device=dev); ed = torch.tensor([4., 8, 16, 32, 64, 128], device=dev); net.train()
    for st in range(a.steps):
        zs = [ZO[i] for i in sorted(np.random.choice(4, a.nl, replace=False))]; L, w, nb = D.batch8(a.bs, a.P, zooms=zs); b = torch.bucketize(L[0]['tot'] / L[0]['zoom'] ** 2, ed, right=True); m = torch.as_tensor(nb, device=dev)[:, None].expand(-1, a.P); cnt.index_put_((m.reshape(-1), b.reshape(-1)), w.reshape(-1), accumulate=True); fr = cnt / cnt.sum(1, keepdim=True); tb = (1 / fr / 7).clamp(max=8); tb = tb / (tb * fr).sum(1, keepdim=True); w = w * tb[m, b]; l1 = l2 = 0               # flat size distribution, as in our second stage
        for l in L:
            u, f = l['u']; lo, q = net(u, f, l['T'], l['T'], l['pk'], l['zoom'], l['edge']); e = mask_loss(lo, l['llr']); l1 = l1 + (e.amin(-1) * w).sum() / w.sum().clamp_min(1e-6) / len(L); M = (lo.detach() > 0).float(); i = torch.einsum('bpmn,bpn->bpm', M, l['wm']); t = (i / (torch.einsum('bpmn,bpn->bpm', M, l['w']) + l['tot'][..., None] - i).clamp_min(1e-6)).clamp(0, 1); l2 = l2 + (F.binary_cross_entropy_with_logits(q, t, reduction='none').mean(-1) * w).sum() / w.sum().clamp_min(1e-6) / len(L)
        loss = l1 + l2; opt.zero_grad(set_to_none=True); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(par, 1.0); opt.step() if torch.isfinite(gn) else print('skipped step', st, flush=True); sch.step(); tl += torch.stack([l1, l2]).detach()
        if (st + 1) % 200 == 0: print('step', st + 1, f'{time.time() - t0:.0f}s', (tl / 200).cpu().numpy().round(3).tolist(), flush=True); tl[:] = 0
    o = evaluate(net, bb, [q for q in a.sets.split(',') if q]); print(NAME, json.dumps(o), f'peak GiB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} {time.time() - t0:.0f}s', flush=True); torch.save(dict(sd=net.state_dict(), args=vars(a), npar=npar, dev=o), f'{OUT}/{NAME}.pt'); json.dump(dict(dev=o, npar=npar, args=vars(a)), open(f'{OUT}/{NAME}.json', 'w'))
