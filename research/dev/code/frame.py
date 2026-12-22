"""One more look, framed by the answer: window = box of the region found so far x (1 + 2 margin). Two uses are stored:
(a) an ordinary look (growth from the poke, reader values), (b) anchored growth: the sure inside is held at 1, the sure outside at 0.
usage: frame.py S SET SEED MARGIN MAXZOOM PART NPARTS -> r5/frm_SET_mMARGIN_PART.npz"""
import sys, os, time; S, st, seed, mg, mz, part, nparts = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
sys.path[:0] = ['<ROUND4>/code', S + '/r4/code']; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, cv2, torch, math; torch.cuda.set_per_process_memory_fraction(.15); from ligh import LIGH, Look, base_grid; import looks
net = LIGH.load(f'<ROUND4>/weights/ligh_s{seed}.pt', dino_weights=S + '/data/dinov2_vits14_reg4.safetensors'); A = {k: v for k, v in np.load(f'{S}/r5/ans_{st}_s{seed}.npz').items()}; imgs, im, cen, masks, grp, g0 = looks.base(S, st); ids = np.arange(len(A['sel']))[part::nparts]; O = {k: [] for k in ('shell', 'R', 'q', 'win', 'zoom', 'pot', 'cut')}


def framed(image, poke, box, T=32):
    """box: y0, x0, y1, x1 in fractions -> a look of T x T tokens (fewer if the frame is narrower) that contains the box and the poke"""
    h, w = image.shape[:2]; gh, gw = base_grid(h, w); s = max((box[2] - box[0]) * gh, (box[3] - box[1]) * gw) * (1 + 2 * mg); z = float(np.clip(T / max(s, 1e-6), 1.0, mz)); th, tw = min(T, int(round(gh * z))), min(T, int(round(gw * z))); H, W = max(th * 14, int(round(gh * z * 14))), max(tw * 14, int(round(gw * z * 14))); cy, cx = (box[0] + box[2]) / 2 * H, (box[1] + box[3]) / 2 * W
    y, x = int(np.clip(round(cy - th * 7), 0, H - th * 14)), int(np.clip(round(cx - tw * 7), 0, W - tw * 14)); y = int(np.clip(y, math.ceil(max(0, poke[1] * H - th * 14 + 14)), min(H - th * 14, max(poke[1] * H - 14, 0)))) if H > th * 14 else 0; x = int(np.clip(x, math.ceil(max(0, poke[0] * W - tw * 14 + 14)), min(W - tw * 14, max(poke[0] * W - 14, 0)))) if W > tw * 14 else 0
    big = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA if H < h else cv2.INTER_CUBIC); py, px = int(np.clip((poke[1] * H - y) // 14, 0, th - 1)), int(np.clip((poke[0] * W - x) // 14, 0, tw - 1)); cut = np.array([y > 2, y < H - th * 14 - 2, x > 2, x < W - tw * 14 - 2], np.float32); return Look(big[y:y + th * 14, x:x + tw * 14], (th, tw), py * tw + px, math.sqrt((H / 14) * (W / 14) / (gh * gw)), cut, (y, x, H, W))


t0 = time.time()
for c in ids:
    j = A['sel'][c]; l, k = A['pick'][c]; y, x, H, W, th, tw = A['win'][c][l]; reg = (A['shell'][c][l][:th * tw] <= k).reshape(th, tw); yy, xx = np.nonzero(reg); box = ((y + yy.min() * 14) / H, (x + xx.min() * 14) / W, (y + yy.max() * 14 + 14) / H, (x + xx.max() * 14 + 14) / W); v = framed(imgs[im[j]], cen[j], box)
    with torch.no_grad():
        (gh, gw), u = v.grid, net.tokens(v.image); Wm, rho = net.springs(u, gh, gw); from ligh import Growth, respond; g = Growth(u, gh, gw, v.poke, Wm, respond(Wm, rho, v.poke)); z, q = net.reader(g)
        # coverage of the new tokens by the old region -> sure inside / sure outside
        full = np.zeros((H, W), np.float32); full[y:y + th * 14, x:x + tw * 14] = np.kron(reg, np.ones((14, 14))); Y, X, HH, WW = v.window; c2 = cv2.resize(full, (WW, HH), interpolation=cv2.INTER_LINEAR)[Y:Y + gh * 14, X:X + gw * 14].reshape(gh, 14, gw, 14).mean((1, 3)); r = max(1, int(round(.5 * v.zoom / math.sqrt(H * W / 196 / np.prod(base_grid(*imgs[im[j]].shape[:2])))))); ke = np.ones((2 * r + 1,) * 2, np.uint8); inn = cv2.erode((c2 > .5).astype(np.uint8), ke, borderType=cv2.BORDER_REPLICATE) > 0; out = cv2.dilate((c2 > .5).astype(np.uint8), ke) == 0; inn.reshape(-1)[v.poke] = True
        fix = torch.from_numpy((inn | out).reshape(-1)).cuda(); val = torch.from_numpy(inn.reshape(-1).astype(np.float64)).cuda(); Wd = Wm[0].double(); L = torch.diag(Wd.sum(-1)) - Wd; fr = ~fix; p = val.clone()
        if int(fr.sum()): p[fr] = torch.linalg.solve(L[fr][:, fr] + 1e-9 * torch.eye(int(fr.sum()), device='cuda', dtype=torch.double), -L[fr][:, fix] @ val[fix])
    sh, R, po = np.full(1024, 255, np.uint8), np.zeros(1024, np.float32), np.zeros(1024, np.float32); sh[:g.N], R[:g.N], po[:g.N] = g.shell.cpu().numpy(), g.R.cpu().numpy(), p.cpu().numpy(); [O[a].append(b) for a, b in dict(shell=sh, R=R, q=q.cpu().numpy(), win=(Y, X, HH, WW, gh, gw), zoom=v.zoom, pot=po, cut=g.window_flags(v.cut)[:, -1].cpu().numpy()).items()]
np.savez(f'{S}/r5/frm_{st}_m{mg:g}_{part}.npz', ids=ids, **{k: np.stack([np.asarray(q) for q in v]) for k, v in O.items()}); print(st, part, len(ids), f'{time.time() - t0:.0f}s')
