"""Batched inference on arbitrary images and pokes: look - grow - read - combine - grow pixels. Used for every evaluation of round 5.

    eng = Engine(S, reader='r3_order_s0', stage2='G_s0')
    out = eng.run(images, im, cen, gt=masks)          # images: list of H x W x 3 uint8; im: image of each poke; cen: n x 2 (x, y) in fractions
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, math, time
from concurrent.futures import ThreadPoolExecutor
RES = HERE
for p in (RES, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path: sys.path.insert(0, p)
import numpy as np, cv2, torch, torch.nn.functional as F
import gh, nets4, backbones, pixgrow as pg
cv2.setNumThreads(1); dev = 'cuda'; ZO = (1., 1.5, 2., 3.)


def base_grid(h, w, long_side=32): s = long_side / max(h, w); return max(1, int(round(h * s))), max(1, int(round(w * s)))


def window(shape, c, z, ps=14, cap=32, g0=None):
    """-> y, x, H, W, th, tw : crop (th*ps x tw*ps at y, x) of the frame resized to H x W; c = (x, y) in fractions of the frame"""
    gh_, gw = g0 or base_grid(*shape[:2]); th, tw = min(cap, int(round(gh_ * z))), min(cap, int(round(gw * z))); H, W = max(th * ps, int(round(gh_ * z * ps))), max(tw * ps, int(round(gw * z * ps))); t = ps * 8 / 14
    H, W = (th * ps if abs(H - th * ps) < t else H), (tw * ps if abs(W - tw * ps) < t else W)
    return int(np.clip(round(c[1] * H - th * ps / 2), 0, H - th * ps)), int(np.clip(round(c[0] * W - tw * ps / 2), 0, W - tw * ps)), H, W, th, tw


def resize(a, H, W): return a if a.shape[:2] == (H, W) else cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if H < a.shape[0] else cv2.INTER_CUBIC)


class Engine:
    def __init__(s, S, reader='r3_order_s0', stage2='G_s0', zooms=ZO, frac=.5, out=None, half=True):
        torch.cuda.set_per_process_memory_fraction(frac); s.S = S; find = lambda n: next(p for p in ([n] if n.endswith('.pt') else [f'{o}/{n}.pt' for o in ((out,) if out else ()) + (f'{S}/r5/out', f'{S}/r4/out')]) if os.path.exists(p))
        c = torch.load(find(reader), map_location=dev, weights_only=False); a = c['args']; bb = a.get('backbone', 'dinov2_s'); s.bb = backbones.Tokens(S, bb, half=half).to(dev); s.ps = s.bb.ps; kw = dict(d=a['d'], trunk=a['trunk'], din=s.bb.dim); sd = list(c['sd'])
        s.halt = gh.GrowHalt(layers=a['layers'], content=bool(a['content']), causal=bool(a['causal']), jepa=a['jepa'], surprise=bool(a.get('surprise', 1)), latin=bool(a.get('latin', 1)), **kw).to(dev).eval(); s.halt.load_state_dict(sd.pop(0)); s.order = None; s.rho = a['rho']
        if a['mode'] == 'order': s.order = nets4.SpringHead(rho=a['rho'], beta=a.get('beta', 10.0), **kw).to(dev).eval(); s.order.load_state_dict(sd.pop(0))
        s.beta = a.get('beta', 10.0); s.pca = c['pca']; s.zooms = zooms; s.net = None; s.pool = ThreadPoolExecutor(int(os.environ.get('CPU', 6)))
        if stage2: s.net = load_stage2(find(stage2))

    # ---- one look at a batch of pokes (every poke its own window)
    @torch.no_grad()
    def tokens(s, crops):
        x = torch.from_numpy(np.stack(crops)).to(dev).permute(0, 3, 1, 2).float() / 255; return s.bb(x)

    @torch.no_grad()
    def system(s, u, g1, g2):
        if s.order is None: return gh.springs(u, gh.geom(g1, g2, 2.0, dev), s.beta), torch.full(u.shape[:2], s.rho, device=dev)
        W, rho, _ = s.order(u, g1, g2); return W, rho

    @torch.no_grad()
    def read(s, u, g1, g2, pk, edge, W=None, R=None, W_=None, rho=None):
        """u: B,N,D ; pk: B,P ; edge: B,P,4 -> Growth, readings"""
        if W_ is None: W_, rho = s.system(u, g1, g2)
        gr = gh.Growth(u, g1, g2, pk, W=W_, R=gh.respond(W_, pk, rho) if R is None else R, pad=True); T = (u - s.pca[0]) @ s.pca[1] if s.pca else None; cur = gr.curves(); q = s.halt(gr, cur, T=T)[0]; M = gr.one_hot(); N = g1 * g2; yy = torch.arange(N, device=dev) // g2; xx = torch.arange(N, device=dev) % g2
        bd = torch.stack([yy == 0, yy == g1 - 1, xx == 0, xx == g2 - 1]).float(); touch = (torch.einsum('bpkn,cn->bpkc', M, bd).cumsum(2) > 0).float(); cut = touch * edge[:, :, None]
        return gr, dict(z=s.halt.state, q=q, w=torch.cat([touch, cut, cut.amax(-1, keepdim=True)], -1))

    def plan(s, images, im, cen, g0=None):
        """windows of every poke at every zoom: n, L, 6"""
        return np.array([[window(images[i].shape, c, z, s.ps, g0=g0) for z in s.zooms] for i, c in zip(im, cen)])

    def crops(s, images, im, wn):
        """crops of a list of (image, window); each resized frame is made once"""
        key = {}; [key.setdefault((int(i), int(w[2]), int(w[3])), None) for i, w in zip(im, wn)]; ks = list(key); fr = dict(zip(ks, s.pool.map(lambda k: resize(images[k[0]], k[1], k[2]), ks))); ps = s.ps
        return [fr[(int(i), int(w[2]), int(w[3]))][w[0]:w[0] + w[4] * ps, w[1]:w[1] + w[5] * ps] for i, w in zip(im, wn)]

    @torch.no_grad()
    def looks(s, images, im, cen, wn):
        """all looks of a batch of pokes that share their grids -> list over looks of (Growth, readings, crops, windows)"""
        o = []
        for l in range(len(s.zooms)):
            w = wn[:, l]; th, tw = int(w[0, 4]), int(w[0, 5]); u_, inv = np.unique(np.concatenate([np.asarray(im)[:, None], w], 1), axis=0, return_inverse=True); inv = inv.reshape(-1); C = s.crops(images, u_[:, 0], u_[:, 1:]); u = s.tokens(C); ps = s.ps
            py = np.clip((cen[:, 1] * w[:, 2] - w[:, 0]) // ps, 0, th - 1).astype(int); px = np.clip((cen[:, 0] * w[:, 3] - w[:, 1]) // ps, 0, tw - 1).astype(int); pk = py * tw + px; e = np.stack([w[:, 0] > 2, w[:, 0] < w[:, 2] - th * ps - 2, w[:, 1] > 2, w[:, 1] < w[:, 3] - tw * ps - 2], 1).astype(np.float32)
            cnt = np.bincount(inv, minlength=len(u_)); P = cnt.max(); slot = np.zeros(len(im), int); seen = {}
            for b, i in enumerate(inv): slot[b] = seen.get(i, 0); seen[i] = slot[b] + 1
            pp = torch.zeros(len(u_), P, dtype=torch.long, device=dev); ed = torch.zeros(len(u_), P, 4, device=dev); ii, jj = torch.from_numpy(inv).to(dev), torch.from_numpy(slot).to(dev); pp[ii, jj] = torch.from_numpy(pk).to(dev); ed[ii, jj] = torch.from_numpy(e).to(dev)
            gr, x = s.read(u, th, tw, pp, ed); o.append(dict(shell=gr.shell[ii, jj], R=gr.R[ii, jj], ks=gr.ks, zoom=math.sqrt(float(w[0, 2]) / ps * float(w[0, 3]) / ps / np.prod(base_grid(*images[im[0]].shape[:2]))), z=x['z'][ii, jj], q=x['q'][ii, jj], w=x['w'][ii, jj], crop=[C[i] for i in inv], win=torch.from_numpy(w).to(dev), th=th, tw=tw, u=u, inv=ii, poke=torch.from_numpy(pk).to(dev)))
        return o

    @torch.no_grad()
    def values(s, lk, seen=None):
        """final value (logit) of every region of every look: B, L, K"""
        x = {k: torch.stack([l[k] for l in lk], 1) for k in ('z', 'q', 'w')}; ks = torch.stack([l['ks'] for l in lk]); zo = torch.tensor([l['zoom'] for l in lk], device=dev)
        if s.net is None: return x['q'] - 100 * (x['w'][..., -1] > 0), ks, zo
        B, L = x['q'].shape[:2]; seen = torch.ones(B, L, dtype=torch.bool, device=dev) if seen is None else seen; return s.net(x, seen, ks, zo)[0], ks, zo

    @torch.no_grad()
    def pixels(s, lk, l, k, cfg=(2000., .01, 14, 4.), iters=30, token=False):
        """region k of look l (per poke) -> potential on the pixels of its crop, padded to the cap: B, 32 ps, 32 ps ; windows"""
        B = len(l); ps = s.ps; Q = 32 * ps; be, la, bd, sl = cfg; L = torch.full((B, 32, 32), -27., device=dev); T = torch.zeros(B, device=dev); Rg = torch.zeros(B, 32, 32, dtype=torch.bool, device=dev); W = torch.zeros(B, 6, dtype=torch.long, device=dev); C = np.zeros((B, Q, Q, 3), np.uint8)
        for b in range(B):
            o = lk[int(l[b])]; th, tw = o['th'], o['tw']; lr = o['R'][b].clamp_min(1e-12).log(); g = o['shell'][b] <= int(k[b]); m = int(g.sum()); v = lr.sort(descending=True)[0]; T[b] = (v[m - 1] + v[min(m, len(v) - 1)]) / 2; L[b, :th, :tw] = lr.reshape(th, tw); Rg[b, :th, :tw] = g.reshape(th, tw); W[b] = o['win'][b]; c = o['crop'][b]; C[b, :c.shape[0], :c.shape[1]] = c
        tok = Rg.repeat_interleave(ps, 1).repeat_interleave(ps, 2)
        if token: return tok.float(), W
        T = T[:, None, None]; up = F.interpolate(torch.maximum(L, T - 3)[:, None], (Q, Q), mode='bicubic', align_corners=False)[:, 0]; f0 = torch.sigmoid((up - T) * sl); yy = torch.arange(Q, device=dev); live = (yy[None] < W[:, 4:5] * ps)[:, :, None] & (yy[None] < W[:, 5:6] * ps)[:, None]
        return pg.grow_pixels(pg.lab(torch.from_numpy(C).to(dev).permute(0, 3, 1, 2).float() / 255), f0, (f0 > .5) & live, live, be, la, int(round(bd * ps / 14)), iters=iters), W

    @torch.no_grad()
    def to_frame(s, pot, W, h, w, bilinear=True):
        """potential on crops -> boolean masks at the size h x w of the frame (all pokes of the batch on frames of one size)"""
        y, x, H, W_, th, tw = W.T.float()[:, :, None]; ps = s.ps; Q = pot.shape[-1]; r = (torch.arange(h, device=dev)[None] + .5) * H / h - y; c = (torch.arange(w, device=dev)[None] + .5) * W_ / w - x; ok = ((r >= 0) & (r < th * ps))[:, :, None] & ((c >= 0) & (c < tw * ps))[:, None]
        r2 = torch.minimum(r.clamp_min(.5), th * ps - .5); c2 = torch.minimum(c.clamp_min(.5), tw * ps - .5); g = torch.stack([(c2 / Q * 2 - 1)[:, None].expand(-1, h, -1), (r2 / Q * 2 - 1)[:, :, None].expand(-1, -1, w)], -1)
        return (F.grid_sample(pot[:, None], g, mode='bilinear' if bilinear else 'nearest', padding_mode='border', align_corners=False)[:, 0] > .5) & ok

    @torch.no_grad()
    def run(s, images, im, cen, gt=None, bs=16, token=False, keep=(), verbose=True, cfg=(2000., .01, 14, 4.), g0=None, hook=None):
        """gt(j) -> list of H x W masks of poke j. -> dict(iou n x T, value, pick, masks as packed bits if 'mask' in keep ...)"""
        im = np.asarray(im); cen = np.asarray(cen, np.float64); n = len(im); wn = s.plan(images, im, cen, g0); t0 = time.time(); key = [(*wn[j, :, 4:].reshape(-1), *images[im[j]].shape[:2]) for j in range(n)]; groups = {}
        for j in range(n): groups.setdefault(key[j], []).append(j)
        O = {}; done = 0
        for k_, js in groups.items():
            for a in range(0, len(js), bs):
                j = np.array(js[a:a + bs]); lk = s.looks(images, im[j], cen[j], wn[j]); v, ks, zo = s.values(lk); B, L, K = v.shape; b = v.reshape(B, -1).argmax(1); l, k = b // K, b % K; h, w = k_[-2:]; G = None if gt is None else np.stack([np.stack([np.asarray(q) > 0 for q in gt(int(t))]) for t in j]); h, w = (h, w) if G is None else G.shape[-2:]; pot, W = s.pixels(lk, l, k, cfg, token=token); M = s.to_frame(pot, W, h, w); put = lambda nm, x: O.setdefault(nm, {}).update(zip(j.tolist(), x))
                put('pick', torch.stack([l, k], 1).cpu().numpy()); put('value', torch.sigmoid(v.reshape(B, -1).amax(1)).cpu().numpy())
                if gt is not None: G = torch.from_numpy(G).to(dev); I = (M[:, None] & G).sum((2, 3)).float(); put('iou', (I / (M[:, None] | G).sum((2, 3)).clamp_min(1)).cpu().numpy())
                if 'mask' in keep: put('mask', [np.packbits(q) for q in M.cpu().numpy()])
                if 'val' in keep: put('val', v.half().cpu().numpy()); put('shell', F.pad(torch.stack([F.pad(q['shell'], (0, 1024 - q['shell'].shape[1]), value=255).clamp(max=255) for q in lk], 1), (0, 0)).to(torch.uint8).cpu().numpy())
                if hook is not None: hook(s, j, lk, v, M, put)
                done += B
                if verbose and done // 400 != (done - B) // 400: print(f'   {done}/{n} {time.time() - t0:.0f}s', *(np.mean([O['iou'][t] for t in O['iou']], 0).round(4),) if gt is not None else (), flush=True)
        return {k: np.stack([v[j] for j in range(n)]) if k != 'mask' else [v[j] for j in range(n)] for k, v in O.items()} | dict(win=wn)


def load_stage2(path):
    import fuse8 as f8; c = torch.load(path, map_location=dev, weights_only=False); a = c['args']; sd = c['sd']; net = f8.Combine(a['d'], a['layers'], drop=0., din=sd['st.weight'].shape[1], latent='im.0.weight' in sd, resid=bool(a['resid']), indep=bool(a['indep']), over=bool(a.get('over', 0)), gain='gn.1.weight' in sd).to(dev).eval(); net.load_state_dict(sd); return net


def boot(d, B=4000, group=None, seed=0):
    """95 % interval of a mean by resampling images (clusters)"""
    r = np.random.default_rng(seed); d = np.asarray(d, float)
    if group is None: return np.percentile(d[r.integers(0, len(d), (B, len(d)))].mean(1), [2.5, 97.5])
    u, i = np.unique(group, return_inverse=True); s = np.bincount(i, d); c = np.bincount(i); k = r.integers(0, len(u), (B, len(u))); return np.percentile(s[k].sum(1) / c[k].sum(1), [2.5, 97.5])
