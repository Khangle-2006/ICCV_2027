"""Stiffness of the untrained springs for another backbone (one look, development sets): IoU of the best cut of the response, and of one common threshold.
usage: beta9.py S BACKBONE b1,b2,... [pokes per set]      env CAP"""
import sys, os; S, nm, bs = sys.argv[1:4]; mx = int(sys.argv[4]) if len(sys.argv) > 4 else 300; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, dev9, nets9 as n9, backbones, gh; dev = 'cuda'; torch.cuda.set_per_process_memory_fraction(.3); bb = backbones.Tokens(S, nm).to(dev); BS = [float(b) for b in bs.split(',')]; C = torch.linspace(-5, -.2, 49, device=dev); sets = ('spelke_dev', 'coco_dev', 'davis_train'); R = np.zeros((len(BS), 3, 2)); V = np.zeros((len(BS), 3, len(C)))
for i, st in enumerate(sets):
    E = dev9.Dev(S, st, zooms=(1.,), mx=mx); I = torch.zeros(len(BS), E.n, len(C), device=dev)
    def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
        c = u @ u.transpose(1, 2) - 1; G = gh.geom(g1, g2, 2., dev)['G']; ok = ix >= 0
        for k, b in enumerate(BS): lr = n9.respond(torch.exp(b * c) * G, torch.full(u.shape[:2], .01, device=dev), pk).log(); M = (lr[:, :, None] > C[None, None, :, None]).float(); it = torch.einsum('bpkn,bpn->bpk', M, cov[:, :, 0]); v = it / (M.sum(-1) + tot[:, :, :1] - it); I[k, ix[ok]] = v[ok]
    E.run(0, bb, fn, bs=8, P=6); R[:, i, 0] = 100 * I.amax(-1).mean(1).cpu().numpy(); V[:, i] = 100 * I.mean(1).cpu().numpy()
for k, b in enumerate(BS): j = V[k].mean(0).argmax(); print(f'{nm:10s} stiffness {b:5.1f} | best cut', ' '.join(f'{v:.1f}' for v in R[k, :, 0]), f'mean {R[k, :, 0].mean():.2f} | one threshold R > {float(C[j].exp()):.2f}:', ' '.join(f'{v:.1f}' for v in V[k, :, j]), f'mean {V[k, :, j].mean():.2f}', flush=True)
