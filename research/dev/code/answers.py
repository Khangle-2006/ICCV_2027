"""Run the released LIGH on every poke of a set and keep all it computed (order, response, values, windows of the four looks),
so that read-outs can be studied without the network.   usage: answers.py S SET SEED [max]  -> r5/ans_SET_sSEED.npz"""
import sys, os, time; S, st, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); mx = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; part, nparts = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
sys.path[:0] = ['<ROUND4>/code', S + '/r4/code']; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch; torch.cuda.set_per_process_memory_fraction(.15); from ligh import LIGH; import looks
net = LIGH.load(f'<ROUND4>/weights/ligh_s{seed}.pt', dino_weights=S + '/data/dinov2_vits14_reg4.safetensors')
imgs, im, cen, masks, grp, g0 = looks.base(S, st); n = len(im); sel = np.arange(n) if n <= mx else np.sort(np.random.default_rng(0).permutation(n)[:mx]); sel = sel[part::nparts]; O = {k: [] for k in ('shell', 'R', 'val', 'win', 'iou', 'pick')}; t0 = time.time()
for c, j in enumerate(sel):
    x = imgs[im[j]]; a = net.segment(x, cen[j], looks=4); sh, R = np.full((4, 1024), 255, np.uint8), np.zeros((4, 1024), np.float32)
    for l, g in enumerate(a.growths): sh[l, :g.N] = g.shell.cpu().numpy(); R[l, :g.N] = g.R.cpu().numpy()
    v = a.values.copy(); b = int(v.argmax()); I = []
    for m in masks(j):
        m = m.astype(bool); M = a.mask
        if M.shape != m.shape: import cv2; M = cv2.resize(M.astype(np.uint8), m.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        I.append((M & m).sum() / max((M | m).sum(), 1))
    O['shell'].append(sh); O['R'].append(R); O['val'].append(v); O['win'].append(a.windows); O['iou'].append(I); O['pick'].append((b // 56, b % 56))
    if c % 300 == 299: print(st, c + 1, np.mean(O['iou'], 0).round(4), f'{time.time() - t0:.0f}s', flush=True)
np.savez(f'{S}/r5/ans_{st}_s{seed}' + (f'_p{part}' if nparts > 1 else '') + '.npz', sel=sel, group=np.asarray(grp)[sel], **{k: np.stack([np.asarray(q) for q in v]) for k, v in O.items()}); print(st, len(sel), 'mean IoU', np.mean(O['iou'], 0).round(4), f'{time.time() - t0:.0f}s')
