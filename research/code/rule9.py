"""Hand-made rules with several looks: the region is every token whose response exceeds c; the look is the closest one in which that region is not cut by the window
(or a fixed one). With untrained springs and with the springs of a trained reader.   usage: rule9.py S READER|none:BACKBONE:BETA [set,set]"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json; S, rd = sys.argv[1:3]; sys.path.insert(0, HERE); import numpy as np, torch, dev9, nets9 as n9, reader9, backbones, gh; torch.cuda.set_per_process_memory_fraction(.3); dev = 'cuda'; ZO = (1., 1.5, 2., 3.); C = torch.linspace(-5, -.2, 49, device=dev); out = {}
if rd.startswith('none'): _, b, beta = rd.split(':'); bb = backbones.Tokens(S, b).to(dev); sp = lambda u, f, g1, g2: (torch.exp(float(beta) * (u @ u.transpose(1, 2) - 1)) * gh.geom(g1, g2, 2., dev)['G'], torch.full(u.shape[:2], .01, device=dev))
else: R_ = reader9.Read(S, rd); bb = R_.bb; sp = lambda u, f, g1, g2: R_.springs(u, f, g1, g2)[:2]
for st in (sys.argv[3] if len(sys.argv) > 3 else 'spelke_dev,coco_dev,davis_train').split(','):
    E = dev9.Dev(S, st, zooms=ZO); I = torch.zeros(E.n, 4, len(C), device=dev); cut = torch.zeros(E.n, 4, len(C), dtype=torch.bool, device=dev)
    for l in range(4):
        def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
            W, rho = sp(u, f, g1, g2); lr = n9.respond(W, rho, pk).log(); N = g1 * g2; yy, xx = torch.arange(N, device=dev) // g2, torch.arange(N, device=dev) % g2; bd = torch.stack([yy == 0, yy == g1 - 1, xx == 0, xx == g2 - 1]).float(); M = (lr[:, :, None] > C[None, None, :, None]).float(); it = torch.einsum('bpkn,bpn->bpk', M, cov[:, :, 0]); v = it / (M.sum(-1) + tot[:, :, :1] - it); t = ((torch.einsum('bpkn,cn->bpkc', M, bd) > 0) & (ed[:, :, None] > 0)).any(-1); ok = ix >= 0; I[ix[ok], l] = v[ok]; cut[ix[ok], l] = t[ok]
        E.run(l, bb, fn, P=4)
    n = torch.arange(E.n, device=dev); r = {f'look {ZO[l]:g}': I[:, l].mean(0) for l in range(4)}; pick = torch.zeros(E.n, len(C), dtype=torch.long, device=dev)
    for l in range(4): pick = torch.where(~cut[:, l], torch.full_like(pick, l), pick)                        # the closest look that does not cut the region
    r['closest uncut look'] = I.gather(1, pick[:, None])[:, 0].mean(0); r['best look (oracle)'] = I.amax(1).mean(0); np.savez(f"{S}/r5/rule_{rd.replace(':', '_')}_{st}.npz", I=I.gather(1, pick[:, None])[:, 0].cpu().numpy(), c=C.cpu().numpy(), one=I.cpu().numpy()); out[st] = {k: v.cpu().numpy() for k, v in r.items()}
K = list(out[next(iter(out))]); c = C.cpu().numpy()
for k in K:
    a = np.stack([out[st][k] for st in out]); j = a.mean(0).argmax(); print(f'{rd[:22]:22s} {k:20s}', 'own threshold per set', ' '.join(f'{100 * v.max():.1f}' for v in a), '| one threshold', f'R > {np.exp(c[j]):.2f}:', ' '.join(f'{100 * v:.1f}' for v in a[:, j]), f'mean {100 * a[:, j].mean():.2f}')
