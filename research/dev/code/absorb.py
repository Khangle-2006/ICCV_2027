"""Can the linear system absorb corrections? Oracle clicks at token level: after the best stop, click the innermost token of the larger error (truth = tokens at least half covered).
Best stop of one look (zoom 1.5 of the dev readings) after 1, 2, 3, 5, 8 clicks for several ways to use the clicks.   usage: absorb.py S READER SET N_OBJECTS"""
import sys, os, time; S, rd, st, mx = sys.argv[1:5]; mx = int(mx); sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, torch.nn.functional as F, nets9 as n9, dev9, reader9; torch.cuda.set_per_process_memory_fraction(.3); dev = 'cuda'; R_ = reader9.Read(S, rd); E = dev9.Dev(S, st, zooms=(float(os.environ.get('Z', 1.5)),), mx=mx); n = 8; t0 = time.time()
blur = lambda m, th, tw: F.avg_pool2d(F.avg_pool2d(m.reshape(-1, 1, th, tw), 3, 1, 1), 3, 1, 1).reshape(m.shape) + 1e-3 * m


def inverse(W, rho): return torch.cholesky_inverse(torch.linalg.cholesky(n9.system(W, rho)))                  # the whole inverse once: every click afterwards is a small solve
def resp(G, idx, sg, va): B, P, C = idx.shape; return n9.from_columns(G.gather(2, idx.reshape(B, 1, P * C).expand(-1, G.shape[1], -1)), idx, sg, va)


def modes(Gs, idx, sg, va):
    """-> dict name -> response used to order the tokens"""
    G, W, rho, u = Gs; pos, neg = va & (sg > 0), va & (sg < .5); a = resp(G, idx, pos.float(), pos); any_ = neg.any(-1, keepdim=True); b = torch.where(any_, resp(G, idx, neg.float(), neg), torch.zeros_like(a)); B, P, C = idx.shape; N = G.shape[1]; o = {'a-b/2': torch.where(b > 0, (a - .5 * b).clamp_min(1e-9 * a), a).clamp_min(1e-12)}; o['a-b'] = torch.where(b > 0, (a - b).clamp_min(1e-9 * a), a).clamp_min(1e-12)
    uc = u.gather(1, idx.reshape(B, P * C, 1).expand(-1, -1, u.shape[-1])).reshape(B, P, C, -1); cs = torch.einsum('bnd,bpcd->bpnc', u, uc); dg = W.sum(-1)
    if C > 1:
        for lam, bt in ((.1, 10.), (.1, 25.), (1., 25.)):                                           # long springs from every click to all tokens that look the same; clicks held
            L = lam * torch.exp(bt * (cs - 1)) * va[:, :, None]; lp, ln = (L * pos[:, :, None]).amax(-1), (L * neg[:, :, None]).amax(-1); A = n9.system(W, rho)[:, None] + torch.diag_embed((lp + ln).double() * dg[:, None].double()); A = A.reshape(B * P, N, N); r = (lp * dg[:, None]).double().reshape(B * P, N, 1); i = idx.reshape(B * P, C); big = 1e6 * va.reshape(B * P, C).double(); A = A + torch.diag_embed(torch.zeros(B * P, N, device=dev, dtype=torch.double).scatter_add_(1, i, big)); r = r.scatter_add(1, i[..., None], (big * sg.reshape(B * P, C).double())[..., None]); x = torch.cholesky_solve(r, torch.linalg.cholesky(A))[..., 0].reshape(B, P, N).float().clamp_min(1e-12); o[f'long {lam:g} {bt:g} held'] = x
            r1 = torch.where(neg.any(-1)[..., None], x / (a + 1e-12), torch.ones_like(x)); o[f'long {lam:g} {bt:g} x a'] = (x * a).clamp_min(1e-12).sqrt()
    else:
        for lam, bt in ((.1, 10.), (.1, 25.), (1., 25.)): o[f'long {lam:g} {bt:g} held'] = a; o[f'long {lam:g} {bt:g} x a'] = a
    return o


names = None; res = {}
def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
    global names
    W, rho, h = R_.springs(u, f, g1, g2); Gs = (inverse(W, rho), W, rho, u); B, P = pk.shape; N = g1 * g2; c = cov[:, :, 0]; T = c > .5; t = tot[:, :, 0]; ok = (ix >= 0) & (T.sum(-1) > 3)
    if names is None: names = list(modes(Gs, pk[..., None], torch.ones(B, P, 1, device=dev), torch.ones(B, P, 1, dtype=torch.bool, device=dev)))
    for nm in names:
        idx = pk[..., None].clone(); sg = torch.ones(B, P, 1, device=dev); va = torch.ones(B, P, 1, dtype=torch.bool, device=dev)
        for k in range(n):
            R = modes(Gs, idx, sg, va)[nm] if k else n9.respond(W, rho, pk); gr = n9.Grown(u, g1, g2, pk, W, R, f=f, idx=idx, sign=sg, valid=va); i = gr.prefix(c); v = i / (gr.ks + t[..., None] - i); b = v.argmax(-1); res.setdefault((nm, k + 1), []).append(v.amax(-1)[ok].cpu()); res.setdefault((nm, 'half', k + 1), []).append(((lambda H: (H * c).sum(-1) / (H.sum(-1) + t - (H * c).sum(-1)))((R > .5).float()))[ok].cpu())
            G = gr.rank < gr.ks[b][..., None]; taken = torch.zeros(B, P, N, device=dev).scatter_(2, idx, 1.) > 0; a1, a2 = blur((T & ~G & ~taken).float(), g1, g2).max(-1), blur((~T & G & ~taken).float(), g1, g2).max(-1); p = a1[0] > a2[0]; new = torch.where(p, a1[1], a2[1]); good = torch.maximum(a1[0], a2[0]) > 0; idx = torch.cat([idx, torch.where(good, new, pk)[..., None]], -1); sg = torch.cat([sg, p.float()[..., None]], -1); va = torch.cat([va, good[..., None]], -1)
            T_iou = None
    if 'ceiling' not in res: res['ceiling'] = []
    H = T.float(); i = (H * c).sum(-1); res['ceiling'].append((i / (H.sum(-1) + t - i))[ok].cpu())
E.run(0, R_.bb, fn, bs=8, P=6); g = lambda k: torch.cat(res[k]).mean().item(); print(rd, st, len(torch.cat(res['ceiling'])), f'{time.time() - t0:.0f}s ceiling {g("ceiling"):.3f}')
for nm in names: print(f'{nm:16s} best stop after 1..8 clicks', ' '.join(f'{g((nm, k)):.3f}' for k in range(1, n + 1)), '| R > 1/2:', ' '.join(f'{g((nm, "half", k)):.3f}' for k in (1, 2, 3, 5, 8)))
