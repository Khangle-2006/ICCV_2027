"""Second opinions at no cost of another look: tokens that follow the poke are poked as well (same factorised system), their beliefs about where growth stops
are translated to the regions of the first chain (IoU between regions) and averaged with the first belief. One look, zoom 1.
usage: peers9.py S READER [sets] [max]"""
import sys, os, time; S, rd = sys.argv[1:3]; sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, dev9, reader9, nets9 as n9; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.25'))); torch.set_grad_enabled(False); dev = 'cuda'; t0 = time.time(); R_ = reader9.Read(S, rd); sets = (sys.argv[3] if len(sys.argv) > 3 else 'spelke_dev,coco_dev,davis_train').split(','); mx = int(sys.argv[4]) if len(sys.argv) > 4 else 400; M = int(os.environ.get('PEERS', 8)); WS = (.25, .5, .75, 1.)


def belief(q, ks):
    """value curve -> probability of every stop: p = K^-1 q (K tridiagonal inverse), negative parts cut off"""
    live = n9.live_stops(ks); s = ks.double(); K = torch.minimum(s[:, None], s[None]) / torch.maximum(s[:, None], s[None]); i = live.nonzero()[:, 0]; p = torch.zeros_like(q, dtype=torch.double); p[..., i] = torch.linalg.solve(K[i][:, i], q[..., i].double()[..., None])[..., 0].clamp_min(0); return (p / p.sum(-1, keepdim=True).clamp_min(1e-9)).float()


tot = {}
for st in sets:
    E = dev9.Dev(S, st, zooms=(1.,), mx=mx); acc = {}
    def fn(u, f, g1, g2, pk, ed, cov, ix, tt):
        W, rho, h = R_.springs(u, f, g1, g2); L_ = torch.linalg.cholesky(n9.system(W, rho)); B, P = pk.shape; N = g1 * g2
        def chain(p): Q = p.shape[1]; e = torch.zeros(B, N, Q, device=dev, dtype=torch.double).scatter_(1, p[:, None], 1.); X = torch.cholesky_solve(e, L_); r = (X / X.gather(1, p[:, None])).transpose(1, 2).float().clamp_min(1e-12); g = n9.Grown(u, g1, g2, p, W, r, f=f); return g, R_.halt(g, h=h)[0]
        gr, q = chain(pk); K = gr.K; v0 = torch.sigmoid(q); ks = gr.ks; it = gr.prefix(cov[:, :, 0]); T = it / (ks + tt[:, :, :1] - it); ok = ix >= 0; k0 = q.argmax(-1); n0 = ks[k0].float(); C0 = gr.one_hot().cumsum(2)
        def note(nm, k): acc.setdefault(nm, []).append(T.gather(2, k[..., None])[..., 0][ok].cpu())
        note('poke alone', k0); note('best', T.argmax(-1)); p0 = belief(v0, ks); same = torch.minimum(ks[:, None], ks[None]).float() / torch.maximum(ks[:, None], ks[None]).float(); note('poke alone, belief', (p0 @ same).argmax(-1))
        for share in (1., .5):
            rk = ((torch.arange(M, device=dev) + .5) / M * (n0 * share).clamp_min(1)[..., None]).long().clamp(0, N - 1); pm = gr.order.gather(2, rk).reshape(B, P * M); gm, qm = chain(pm); vm = torch.sigmoid(qm).reshape(B, P, M, K); Cm = gm.one_hot().cumsum(2).reshape(B, P, M, K, N); inter = torch.einsum('bpkn,bpmln->bpmkl', C0, Cm); U = inter / (ks[:, None] + ks[None] - inter); pb = belief(vm, ks)
            V = {'belief': torch.einsum('bpmkl,bpml->bpmk', U, pb), 'nearest': (U + vm[..., None, :] - 1).amax(-1), 'near x value': (U.amax(-1) * vm.gather(3, U.argmax(-1)))}
            for nm, v in V.items():
                for w in WS: note(f'{nm}, inner {share:g}, weight {w:g}', ((1 - w) * (p0 @ same if nm == 'belief' else v0) + w * v.mean(2)).argmax(-1))
    E.run(0, R_.bb, fn, bs=8)
    for k, v in acc.items(): tot.setdefault(k, {})[st] = float(torch.cat(v).mean())
    print(st, f'{time.time() - t0:.0f}s', flush=True)
for k, v in sorted(tot.items(), key=lambda q: -sum(q[1].values())): print(f'{k:40s}', ' '.join(f'{100 * x:5.1f}' for x in v.values()), f' mean {100 * np.mean(list(v.values())):.2f}')
