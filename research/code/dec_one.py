"""One poke per object with the mask-decoder control: same looks, same pixel growth, M answers: highest predicted IoU first, then (DEC_HOW=overlap) those that overlap less than half with every
earlier one, and when none is left the remaining masks by predicted IoU, or (DEC_HOW=top) simply the next best. DEC_LOOKS=1: the first answer comes from the first look. DEC_PIX=plain: no pixel step.
usage: dec_one.py S NAME SET [part nparts]   (SET as in score9.py, or spelke_off for the official SpelkeBench file; sealed sets need SEALED=open)"""
import sys, os, time, math; S, name, st = sys.argv[1:4]; part, np_ = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work')
_a = sys.argv; sys.argv = [_a[0], S, 'x']; import numpy as np, cv2, torch, dec9, backbones, pixgrow as pg, engine9 as e9, sets5; sys.argv = _a; import torch.nn.functional as F; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.35'))); dev = 'cuda'; OUT = dec9.OUT; Base = e9.Model; CAP, CAPG = float(os.environ.get('CAP', 0)), float(os.environ.get('CAPG', 0)); HOW, LOOKS, STEP = os.environ.get('DEC_HOW', 'overlap'), int(os.environ.get('DEC_LOOKS', 4)), os.environ.get('DEC_PIX', 'ours')


class DecModel:
    """the interface of engine9.Model that the scoring scripts use: start, answer, several"""
    def __init__(s, S, name):
        c = torch.load(f'{OUT}/{name}.pt', map_location=dev, weights_only=False); a = c['args']; s.bb = backbones.Tokens(S, a['backbone'], extra=[int(v) for v in a['extra'].split('+') if v]).to(dev); s.net = dec9.Dec(s.bb.din, a['d'], a['trunk'], a['layers'], a['multi'], 0.).to(dev).eval(); s.net.load_state_dict(c['sd']); s.ps = s.bb.ps; s.multi = a['multi']; s.host = Base.__new__(Base); s.host.ps = s.ps; s.host.zooms = e9.ZO; from concurrent.futures import ThreadPoolExecutor; s.pool = ThreadPoolExecutor(6)

    @torch.no_grad()
    def start(s, images, im, clicks):
        """all looks of a batch of objects on frames with equal grids -> logits of every mask of every look"""
        B = len(im); ps = s.ps; L = []
        for z in e9.ZO:
            w = np.array([e9.window(images[i].shape, c[0][:2], z, ps) for i, c in zip(im, clicks)]); th, tw = int(w[0, 4]), int(w[0, 5]); u_, inv = np.unique(np.concatenate([np.asarray(im)[:, None], w], 1), axis=0, return_inverse=True); inv = inv.reshape(-1); key = sorted({(int(q[0]), int(q[3]), int(q[4])) for q in u_}); fr = dict(zip(key, s.pool.map(lambda k: e9.resize(images[k[0]], k[1], k[2]), key))); C = np.stack([fr[(int(q[0]), int(q[3]), int(q[4]))][q[1]:q[1] + th * ps, q[2]:q[2] + tw * ps] for q in u_]); X = C
            if CAP: low = {i: e9.plain(images[i], CAP * z ** CAPG) for i in {k[0] for k in key}}; fl = dict(zip(key, s.pool.map(lambda k: e9.resize(low[k[0]], k[1], k[2]), key))); X = np.stack([fl[(int(q[0]), int(q[3]), int(q[4]))][q[1]:q[1] + th * ps, q[2]:q[2] + tw * ps] for q in u_])
            u, f = s.bb(torch.from_numpy(X).to(dev).permute(0, 3, 1, 2).float() / 255); i = torch.from_numpy(inv).to(dev); pk = torch.tensor([int(np.clip((c[0][1] * w[b, 2] - w[b, 0]) // ps, 0, th - 1)) * tw + int(np.clip((c[0][0] * w[b, 3] - w[b, 1]) // ps, 0, tw - 1)) for b, c in enumerate(clicks)], device=dev)[:, None]; edge = torch.from_numpy(np.stack([w[:, 0] > 2, w[:, 0] < w[:, 2] - th * ps - 2, w[:, 1] > 2, w[:, 1] < w[:, 3] - tw * ps - 2], 1).astype(np.float32)).to(dev)[:, None]
            zoom = math.sqrt(float(w[0, 2]) / ps * float(w[0, 3]) / ps / np.prod(e9.base_grid(*images[im[0]].shape[:2]))); lo, q = s.net(u[i], f[i], th, tw, pk, zoom, edge); lo = lo[:, 0].scatter(2, pk[:, None].expand(-1, s.multi, -1), 20.); L.append(dict(w=w, win=torch.from_numpy(w).to(dev), th=th, tw=tw, C=C, inv=inv, lo=lo, q=q[:, 0]))
        return dict(B=B, L=L, poke=[c[0][:2] for c in clicks])

    @torch.no_grad()
    def pixels(s, st, l, k, token=False, cfg=e9.PIX):
        """mask k of look l -> potential on the pixels, with the same colour system as ours (prior = the decoder's own soft mask)"""
        B, ps = st['B'], s.ps; Q = 32 * ps; P = torch.full((B, 32, 32), -20., device=dev); W = torch.zeros(B, 6, dtype=torch.long, device=dev); C = np.zeros((B, Q, Q, 3), np.uint8); pin = np.full((B, Q, Q), -1, np.int8); near = np.zeros((B, Q, Q), np.uint8)
        for b in range(B): a = st['L'][int(l[b])]; th, tw = a['th'], a['tw']; P[b] = F.pad(a['lo'][b, int(k[b])].reshape(1, 1, th, tw), (0, 32 - tw, 0, 32 - th), mode='replicate')[0, 0]; x, y = st['poke'][b]; q = (int(x * float(a['w'][b, 3]) - float(a['w'][b, 1]) + 1e-6), int(y * float(a['w'][b, 2]) - float(a['w'][b, 0]) + 1e-6)); cv2.circle(near[b], q, cfg['band'], 1, -1); cv2.circle(pin[b].view(np.uint8), q, cfg['r'], 1, -1); W[b] = a['win'][b]; c = a['C'][a['inv'][b]]; C[b, :c.shape[0], :c.shape[1]] = c
        if token: return (P > 0).float().repeat_interleave(ps, 1).repeat_interleave(ps, 2), W
        f0 = torch.sigmoid(F.interpolate(P.clamp(-6, 6)[:, None], (Q, Q), mode='bicubic', align_corners=False)[:, 0])
        if STEP == 'plain': return f0, W
        yy = torch.arange(Q, device=dev); live = (yy[None] < W[:, 4:5] * ps)[:, :, None] & (yy[None] < W[:, 5:6] * ps)[:, None]; return pg.grow_pixels(pg.lab(torch.from_numpy(C).to(dev).permute(0, 3, 1, 2).float() / 255), f0, f0 > .5, live, cfg['beta'], cfg['lam'], int(round(cfg['band'] * ps / 14)), iters=cfg['iters'], pin=torch.from_numpy(pin).to(dev), near=torch.from_numpy(near).to(dev) > 0), W

    def values(s, st):
        v = torch.stack([a['q'] for a in st['L']], 1).clone()
        if LOOKS == 1: v[:, 1:] -= 50                                                              # the other looks come after the first, in their own order
        return v

    @torch.no_grad()
    def answer(s, st, size, token=False):
        v = s.values(st); B, L, K = v.shape; b = v.reshape(B, -1).argmax(1); pot, W = s.pixels(st, b // K, b % K, token); return s.host.to_frame(pot, W, *size), dict(value=torch.sigmoid(v.reshape(B, -1).amax(1)), v=v)

    @torch.no_grad()
    def several(s, st, size, m=3, overlap=.5, token=False, cells=64):
        v = s.values(st); B, L, K = v.shape; c = (torch.arange(cells, device=dev) + .5) / cells; A = []
        for a in st['L']: w = a['win'].float(); ty = ((c[None] * w[:, 2:3] - w[:, 0:1]) / s.ps).floor(); tx = ((c[None] * w[:, 3:4] - w[:, 1:2]) / s.ps).floor(); ok = ((ty >= 0) & (ty < a['th']))[:, :, None] & ((tx >= 0) & (tx < a['tw']))[:, None]; i = (ty.clamp(0, a['th'] - 1)[:, :, None] * a['tw'] + tx.clamp(0, a['tw'] - 1)[:, None]).long(); A.append((a['lo'] > 0).gather(2, i.reshape(B, 1, -1).expand(-1, K, -1)) & ok.reshape(B, 1, -1))
        A = torch.cat(A, 1).float(); n = A.sum(-1); u = v.reshape(B, -1).clone(); rest = u.clone(); b = torch.arange(B, device=dev); out = []
        for _ in range(m):
            j = torch.where(u.amax(1) > -1e4, u.argmax(1), rest.argmax(1)); pot, W = s.pixels(st, j // K, j % K, token); out.append(s.host.to_frame(pot, W, *size)); i = torch.einsum('bkn,bn->bk', A, A[b, j]); io = i / (n + n[b, j][:, None] - i).clamp_min(1e-6)
            if HOW == 'overlap': u = torch.where(io >= overlap, torch.full_like(u, -2e4), u)
            u[b, j] = -2e4; rest[b, j] = -2e4
        return torch.stack(out), v


if __name__ == '__main__':
    import runpy; e9.Model = lambda S_, r_, g_=None, **k: DecModel(S_, name); os.environ.setdefault('TAG', name)                  # the scoring scripts themselves stay the same
    if st == 'spelke_off': sys.argv = [os.path.dirname(os.path.abspath(__file__)) + '/official.py', S, name, 'none', os.environ.get('WHICH', 'dev'), str(part), str(np_)]
    else: sys.argv = [os.path.dirname(os.path.abspath(__file__)) + '/score9.py', S, name, 'none', st, str(part), str(np_)]
    runpy.run_path(sys.argv[0], run_name='__main__')
