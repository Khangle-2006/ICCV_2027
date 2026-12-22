"""Does the detail of the test images matter? Training frames hold 256 pixels on the short side; here the dev images are cut down to the same detail and scored again.
usage: blur9.py S READER [set,set] [max]"""
import sys, os; S, rd = sys.argv[1:3]; sets = (sys.argv[3] if len(sys.argv) > 3 else 'coco_dev,davis_train').split(','); mx = int(sys.argv[4]) if len(sys.argv) > 4 else None; sys.path.insert(0, S + '/r5/code'); import numpy as np, torch, cv2, dev9, reader9; torch.cuda.set_per_process_memory_fraction(.25); torch.set_grad_enabled(False); dev = 'cuda'; R = reader9.Read(S, rd); ZO = (1., 1.5, 2., 3.)
def soft(x, s):
    h, w = x.shape[:2]; f = s / min(h, w)
    return x if f >= 1 else cv2.resize(cv2.resize(x, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
for st in sets:
    E = dev9.Dev(S, st, zooms=ZO, mx=mx); keep = E.imgs
    for s in [int(v) for v in os.environ.get('SIDES', '1000000000,256').split(',')]:
        E.imgs = keep if s > 10 ** 6 else [soft(np.asarray(x), s) for x in keep]; I = torch.zeros(E.n, 4, 56, device=dev); Q = torch.zeros(E.n, 4, 56, device=dev)
        for l in range(4):
            def fn(u, f, g1, g2, pk, ed, cov, ix, tot): gr, x = R.read(u, f, g1, g2, pk, ed); it = gr.prefix(cov[:, :, 0]); v = it / (gr.ks + tot[:, :, :1] - it); ok = ix >= 0; I[ix[ok], l] = v[ok]; Q[ix[ok], l] = (x['q'] - 100 * (x['w'][..., -1] > 0))[ok].float()
            E.run(l, R.bb, fn)
        n = torch.arange(E.n, device=dev); c = [round(100 * I[n, l, Q[:, l].argmax(1)].mean().item(), 1) for l in range(4)]; b = Q.reshape(E.n, -1).argmax(1); print(rd, st, E.n, 'detail', 'full' if s > 10 ** 6 else s, '| each look alone', c, '| four looks', round(100 * I.reshape(E.n, -1)[n, b].mean().item(), 1), '| best region per look', [round(100 * I[:, l].amax(1).mean().item(), 1) for l in range(4)], 'all', round(100 * I.amax((1, 2)).mean().item(), 1), flush=True)
