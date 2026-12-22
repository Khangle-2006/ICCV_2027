"""Baselines without our training, one look at zoom 1, token level: similarity to the poked token, and the plain elastic response, each with the usual cuts.
Thresholds marked "tuned" are the best single number for that dev set (an advantage we do not take ourselves).   usage: base9.py S BACKBONE [set,set] [max]"""
import sys, os, time, json; S, name = sys.argv[1:3]; sets = (sys.argv[3] if len(sys.argv) > 3 else 'spelke_dev,coco_dev,davis_train').split(','); mx = int(sys.argv[4]) if len(sys.argv) > 4 else None; sys.path.insert(0, S + '/r5/code')
import numpy as np, torch, backbones, dev9, nets9 as n9, gh; torch.cuda.set_per_process_memory_fraction(.35); dev = 'cuda'; bb = backbones.Tokens(S, name).to(dev); BE = dict(dinov2_s=20., dinov2_b=20., dinov3_s=26., dinov3_sp=25., dinov3_b=25., pe_s=13., tips_b=20.)[name]; out = {}


def otsu(x, bins=128):
    """x: ..,N -> threshold per map (largest between-class variance)"""
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True); z = ((x - lo) / (hi - lo).clamp_min(1e-9)); b = (z * (bins - 1)).round().long(); h = torch.zeros(*x.shape[:-1], bins, device=x.device).scatter_add_(-1, b, torch.ones_like(z)); p = h / h.sum(-1, keepdim=True); v = torch.arange(bins, device=x.device) / (bins - 1.); w = p.cumsum(-1); m = (p * v).cumsum(-1); s = (m[..., -1:] * w - m) ** 2 / (w * (1 - w)).clamp_min(1e-9); t = s[..., :-1].argmax(-1, keepdim=True); return lo + (hi - lo) * (t + .5) / (bins - 1)


for st in sets:
    E = dev9.Dev(S, st, zooms=(1.,), mx=mx); A = {}; t0 = time.time()
    def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
        c = cov[:, :, 0]; t = tot[:, :, 0]; ok = ix >= 0; B, P = pk.shape; N = g1 * g2; up = u.gather(1, pk[..., None].expand(-1, -1, u.shape[-1])); cs = torch.einsum('bnd,bpd->bpn', u, up); W = torch.exp(BE * (torch.einsum('bnd,bmd->bnm', u, u) - 1) - torch.cdist(gh.grid_pos(g1, g2, dev), gh.grid_pos(g1, g2, dev))[None] ** 2 / 8); W = W * (1 - torch.eye(N, device=dev)); rho = torch.full((B, N), .01, device=dev); R = n9.respond(W, rho, pk)
        iou = lambda M: ((M * c).sum(-1) / (M.sum(-1) + t - (M * c).sum(-1)).clamp_min(1e-6))[ok].cpu()
        for nm, x in (('similarity', cs), ('elastic response', R.log())):
            M = (x > otsu(x)).float(); A.setdefault(f'{nm}, Otsu', []).append(iou(M)); o = x.sort(-1, descending=True); cc = c.gather(-1, o[1]).cumsum(-1); n = torch.arange(1, N + 1, device=dev).float(); full = cc / (n + t[..., None] - cc); A.setdefault(f'{nm}, best cut (oracle)', []).append(full.amax(-1)[ok].cpu())
            for th in (np.linspace(.2, .95, 31) if nm == 'similarity' else np.linspace(-8, -.2, 40)): A.setdefault((nm, float(th)), []).append(iou((x > th).float()))
        o = R.sort(-1, descending=True)[1]; Wo = W.gather(1, o[..., None].expand(-1, -1, -1, N).reshape(B, P * N, 1, N)[:, :0].reshape(B, 0, N)) if False else None
        deg = W.sum(-1); d = deg[:, None].expand(-1, P, -1).gather(-1, o).cumsum(-1); cut = torch.stack([torch.stack([(lambda w: (w.sum(-1).cumsum(0) - 2 * torch.tril(w).sum(-1).cumsum(0)))(W[b][o[b, p]][:, o[b, p]]) for p in range(P)]) for b in range(B)]); phi = cut / torch.minimum(d, deg.sum(-1)[:, None, None] - d).clamp_min(1e-9); phi[..., :3] = 9; phi[..., int(.7 * N):] = 9; k = phi.argmin(-1, keepdim=True); cc = c.gather(-1, o).cumsum(-1); n = torch.arange(1, N + 1, device=dev).float(); A.setdefault('elastic response, smallest conductance', []).append((cc / (n + t[..., None] - cc)).gather(-1, k)[..., 0][ok].cpu())
    E.run(0, bb, fn, bs=8, P=8); r = {k: float(torch.cat(v).mean()) for k, v in A.items()}
    for nm in ('similarity', 'elastic response'): b = max((v, k[1]) for k, v in r.items() if isinstance(k, tuple) and k[0] == nm); r[f'{nm}, one tuned threshold'] = b[0]; r[f'{nm}, the threshold'] = b[1]
    out[st] = {k: round(v, 4) for k, v in r.items() if not isinstance(k, tuple)}; print(name, st, E.n, f'{time.time() - t0:.0f}s', out[st], flush=True)
json.dump(out, open(f'{S}/r5/base_{name}.json', 'w'))
