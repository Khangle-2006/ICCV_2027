"""Do image contours tell where a thing ends? Dev pokes, one look: value of the contour curves at the best stop of the chain, against the stops around it (sizes x0.5 .. x2)."""
import sys, os; S, rd = sys.argv[1:3]; sys.path.insert(0, S + '/r5/code'); import numpy as np, torch, backbones, dev9, nets9 as n9, reader9; torch.cuda.set_per_process_memory_fraction(.2); torch.set_grad_enabled(False); dev = 'cuda'
R = reader9.Read(S, rd); bb = backbones.Tokens(S, 'dinov3_sp', extra=(5, 8), px=True).to(dev)
for st in ('spelke_dev', 'coco_dev', 'davis_train'):
    E = dev9.Dev(S, st, zooms=(float(sys.argv[3]) if len(sys.argv) > 3 else 1.,), mx=300); out = []
    def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
        W, rho, h = R.springs(u, f[..., :R.bb.din], g1, g2); gr = n9.Grown(u, g1, g2, pk, W, n9.respond(W, rho, pk), f=f); c = gr.contour(); cu = gr.curves(); it = gr.prefix(cov[:, :, 0]); io = it / (gr.ks + tot[:, :, :1] - it); b, k = io.max(-1); ok = (ix >= 0) & (b > .6)
        lk = gr.ks.float().log(); near = ((lk[None, None] - lk[k][..., None]).abs() < .7) & ((lk[None, None] - lk[k][..., None]).abs() > .15)
        for nm, v in (('contour', c[..., 0]), ('weak', -c[..., 1]), ('ratio', c[..., 2]), ('feature contrast', cu[..., 2]), ('feature weak', -cu[..., 3]), ('drop', cu[..., 1])):
            at = v.gather(2, k[..., None]); p = ((v < at) & near).float().sum(-1) / near.sum(-1).clamp_min(1); out.append((nm, p[ok & (near.sum(-1) > 3)].cpu().numpy()))
    E.run(0, bb, fn, bs=8); print(st, E.L[0]['grid'], ' '.join(f'{nm} {100 * np.concatenate([q for m, q in out if m == nm]).mean():.0f}' for nm in ('contour', 'weak', 'ratio', 'feature contrast', 'feature weak', 'drop')), '(50 = says nothing)', flush=True)
