"""What can a look hold at all? For dev objects: IoU of the best token mask (tokens at least half covered), best stop of the chain after 1 and after n clicks, per look; and the same
for a tight frame around the true object (box x 1.4), which a second glance could take once the first answer is known.   usage: ceil.py S READER SET N_CLICKS N_OBJECTS"""
import sys, os, time; S, rd, st, n, mx = sys.argv[1:6]; n, mx = int(n), int(mx); sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, torch, cv2, engine9 as e9, sets5, nets9 as n9; torch.cuda.set_per_process_memory_fraction(.3); dev = 'cuda'; import looks
imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(4).permutation(len(im))[:mx]); M = [(np.asarray(masks(j)[0]) > 0).astype(np.uint8) for j in sel]; I = [imgs[im[j]] if imgs[im[j]].shape[:2] == m.shape else cv2.resize(imgs[im[j]], m.shape[::-1], interpolation=cv2.INTER_CUBIC) for j, m in zip(sel, M)]; m = e9.Model(S, rd); ps = m.ps; t0 = time.time(); out = []


def cover(G, H, W): return cv2.resize(G.astype(np.float32), (int(W), int(H)), interpolation=cv2.INTER_AREA if H < G.shape[0] else cv2.INTER_LINEAR)


@torch.no_grad()
def chain(u, f, th, tw, c, tot, clicks):
    """tokens of one look, coverage c, clicks [(token, sign)] -> ceiling, best stop after the first click, best stop after all"""
    r = [float(c[c > .5].sum() / ((c > .5).sum() + tot - c[c > .5].sum()).clamp_min(1e-6))]; W, rho, h = m.R.springs(u, f, th, tw)
    for k in (1, len(clicks)):
        idx = torch.tensor([[[t for t, _ in clicks[:k]]]], device=dev); sg = torch.tensor([[[float(p) for _, p in clicks[:k]]]], device=dev); va = torch.ones_like(idx, dtype=torch.bool); gr = n9.Grown(u, th, tw, idx[:, :, 0], W, n9.respond_clicks(W, rho, idx, sg, va), f=f, idx=idx, sign=sg, valid=va); i = gr.prefix(c[None, None]); r.append(float((i / (gr.ks + tot - i)).max()))
    return r


def tokclicks(c, th, tw, p0, n):
    """oracle corrections at the level of the tokens: after the best stop, click the innermost token of the larger error"""
    return [(p0, 1)]


for j in range(len(M)):
    H, W = M[j].shape; G = M[j]; ck = sets5.Clicker(G.astype(np.int8)); pts = [ck.next(np.zeros_like(G, bool))]; row = []
    ys, xs = np.nonzero(G); cy, cx, side = (ys.min() + ys.max() + 1) / 2, (xs.min() + xs.max() + 1) / 2, 1.4 * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1, 24)
    c0 = [e9.frac(pts[0], (H, W))]; s = m.start(I, [j], [c0])
    for l in s['L']: y, x, HH, WW, th, tw = l['w'][0]; g = cover(G, HH, WW); c = torch.from_numpy(g[y:y + th * ps, x:x + tw * ps].reshape(th, ps, tw, ps).mean((1, 3)).reshape(-1)).to(dev); row += chain(l['u'], l['f'], int(th), int(tw), c, torch.tensor(float(g.sum() / ps ** 2), device=dev), [(int(l['idx'][0][0]), 1)])[:2]
    a, b = cy - side / 2, cx - side / 2; A = np.float32([[32 * ps / side, 0, -b * 32 * ps / side], [0, 32 * ps / side, -a * 32 * ps / side]]); im_ = cv2.warpAffine(I[j], A, (32 * ps, 32 * ps), flags=cv2.INTER_CUBIC if side < 32 * ps else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE); g = cv2.warpAffine(G.astype(np.float32), A, (32 * ps, 32 * ps), flags=cv2.INTER_LINEAR); c = torch.from_numpy(g.reshape(32, ps, 32, ps).mean((1, 3)).reshape(-1)).to(dev); u, f = m.R.bb(torch.from_numpy(im_[None]).to(dev).permute(0, 3, 1, 2).float() / 255); y0, x0 = pts[0][0], pts[0][1]; t = int(np.clip((y0 + .5 - a) / side * 32, 0, 31)) * 32 + int(np.clip((x0 + .5 - b) / side * 32, 0, 31)); row += chain(u, f, 32, 32, c, c.sum(), [(t, 1)])[:2]; out.append(row)
o = np.array(out); print(rd, st, len(o), f'{time.time() - t0:.0f}s'); [print(f'{nm:10s} ceiling of the token grid {o[:, 2 * k].mean():.3f}   best stop, one click {o[:, 2 * k + 1].mean():.3f}') for k, nm in enumerate(['zoom 1', 'zoom 1.5', 'zoom 2', 'zoom 3', 'tight'])]; print('best look: ceiling', o[:, 0:8:2].max(1).mean().round(3), 'best stop', o[:, 1:8:2].max(1).mean().round(3), '| with tight', o[:, 1::2].max(1).mean().round(3))
