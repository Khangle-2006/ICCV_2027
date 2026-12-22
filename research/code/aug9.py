"""Training batches for any frozen backbone (copy of aug4.py and of the four-look batches of cache8.py with the patch size as a variable)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import os, sys, math, cv2, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, HERE)
import data4, gh, twins
from aug4 import cells
ZO = (1., 1.5, 2., 3.)


def frames(C, parts, root, sharp):
    """anchor frames as bytes, 256 x 256 or (sharp) the same frames cut from the original clips at 512 x 512 (sharp.py)"""
    if not sharp: return torch.cat([torch.from_numpy(np.load(f'{root(p)}/r4/k400/{p}_img.npy', mmap_mode='r')[c['ok']]) for c, p in zip(C, parts)])
    I = np.empty((sum(int(c['ok'].sum()) if c['ok'].dtype == bool else len(c['ok']) for c in C), 512, 512, 3), np.uint8); a = 0
    for c, p in zip(C, parts):
        j = np.flatnonzero(c['ok']) if c['ok'].dtype == bool else c['ok']; f = f'{BIG}/data/r4/k400/{p}_img512.npy'
        if os.path.exists(f): I[a:a + len(j)] = np.load(f, mmap_mode='r')[j]
        else:                                                                                      # the source has no more detail than the 256-pixel frames
            q = np.load(f'{root(p)}/r4/k400/{p}_img.npy', mmap_mode='r')
            for k, i in enumerate(j): I[a + k] = cv2.resize(q[i], (512, 512), interpolation=cv2.INTER_CUBIC)
        a += len(j)
    assert a == len(I); return torch.from_numpy(I)


class Aug:
    def __init__(s, S, parts, dev='cuda', held=False, shuffle=False, maxclips=None, bb=None, sharp=False):
        s.R = 512 if sharp else 256; s.bb = bb; s.ps = bb.ps; s.dev = dev; root = lambda p: S if p[0] == 'p' else BIG + '/data'; C = [cells(root(p), p) for p in parts]; s.y = torch.cat([c['y'] for c in C]); s.v = torch.cat([c['v'] for c in C]); s.pw = torch.cat([c['pw'] for c in C]); s.clip = np.concatenate([c['clip'] + 100000 * int(p[1:]) for c, p in zip(C, parts)])
        s.img = frames(C, parts, root, sharp); ho = s.clip % 20 == 0; keep = ho if held else ~ho
        if maxclips: u = np.unique(s.clip[keep]); u = np.random.default_rng(11).permutation(u)[:maxclips]; keep = keep & np.isin(s.clip, u)
        s.src = torch.arange(len(s.y))                                                              # which anchor the motion is read from
        if shuffle: r = np.random.default_rng(5); q = np.flatnonzero(keep); p_ = r.permutation(q); s.src[torch.from_numpy(q)] = torch.from_numpy(p_)
        mv = (s.pw.sum(1) > 0)[s.src].numpy(); s.mov = torch.from_numpy(np.flatnonzero(keep & mv)); s.all = torch.from_numpy(np.flatnonzero(keep)); s.nclips = len(np.unique(s.clip[keep]))

    @torch.no_grad()
    def tokens(s, x):
        return s.bb(x)

    def coarser(s, I, T):
        """random detail: every window is shown with 2 to 16 source pixels per token, whatever its zoom, so that blur says nothing about the zoom"""
        b = len(I); k = torch.exp(torch.rand(b) * math.log(16 / 2)) * 2; out = []
        for i in range(b): n = int(min(round(float(k[i]) * T), T * s.ps)); out.append(I[i:i + 1] if n >= T * s.ps or torch.rand(1).item() > s.detail else F.interpolate(F.interpolate(I[i:i + 1], (n, n), mode='area'), (T * s.ps, T * s.ps), mode='bicubic', align_corners=False).clamp(0, 1))
        return torch.cat(out)

    def window(s, idx, T, zoom, gen=None):
        """T x T tokens showing a window of anchor idx; zoom = tokens per base token. -> image, motion, variance, poke weights"""
        b = len(idx); d = s.dev; rnd = lambda *q: torch.rand(*q, device=d, generator=gen); size = (T / (32.0 * zoom)).clamp(max=1.0); x0 = rnd(b) * (1 - size); y0 = rnd(b) * (1 - size); fl = (rnd(b) < .5).float() if gen is None else torch.zeros(b, device=d); im = s.img[idx].to(d).permute(0, 3, 1, 2).float() / 255
        def grid(n):
            t = (torch.arange(n, device=d) + .5) / n; tx = t[None] * (1 - fl[:, None]) + (1 - t)[None] * fl[:, None]; gx = (x0[:, None] + tx * size[:, None]) * 2 - 1; gy = (y0[:, None] + t[None] * size[:, None]) * 2 - 1; return torch.stack([gx[:, None].expand(b, n, n), gy[:, :, None].expand(b, n, n)], -1)
        k = 2 if s.R * float(size.max()) > 1.01 * T * s.ps else 1; I = F.grid_sample(im, grid(T * s.ps * k), mode='bicubic', padding_mode='border', align_corners=False); I = F.avg_pool2d(I, k) if k > 1 else I
        if getattr(s, 'detail', 0) > 0: I = s.coarser(I, T)
        j = s.src[idx]; y, v = s.y[j].to(d).float(), s.v[j].to(d).float(); H = y.shape[1]; g = grid(2 * T); f = torch.cat([y.permute(0, 1, 4, 2, 3).reshape(b, 2 * H, 64, 64), v], 1); f = F.grid_sample(f, g, mode='nearest', padding_mode='border', align_corners=False)
        w = 1 / f[:, 2 * H:].clamp_min(1e-3); yy = f[:, :2 * H].reshape(b, H, 2, 2 * T, 2 * T); W = F.avg_pool2d(w, 2); m = F.avg_pool2d((yy * w[:, :, None]).reshape(b, 2 * H, 2 * T, 2 * T), 2).reshape(b, H, 2, T, T) / W[:, :, None]; sp = F.avg_pool2d((((yy - m.reshape(b * H, 2, T, T).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(b, H, 2, 2 * T, 2 * T)) ** 2).mean(2) * w), 2) / W; V = 1 / W + sp
        pw = F.grid_sample(s.pw[j].to(d).reshape(b, 1, 32, 32), grid(T), mode='nearest', align_corners=False)[:, 0]; mot = ((m ** 2).sum(2) / V).max(1)[0] > 9.0; return I, m, V, pw * mot

    @torch.no_grad()
    def batch(s, B, mosaic=0.5, zmax=2.5, zmin=0.5, gen=None):
        """-> tokens B,1024,384 ; y B,H,1024,2 ; v B,H,1024 ; poke weights B,1024 ; tile id B,1024"""
        d = s.dev; nm = int(round(B * mosaic)); ns = B - nm; pick = lambda n: s.mov[torch.randint(0, len(s.mov), (n,), generator=None if gen is None else torch.Generator().manual_seed(int(torch.randint(0, 2**31, (1,), device=d, generator=gen))))]; out = []
        if ns: out.append((*s.window(pick(ns), 32, torch.exp(torch.rand(ns, device=d, generator=gen) * math.log(zmax)), gen), torch.zeros(ns, 32, 32, device=d)))
        tw = getattr(s, 'twin', 0)
        if ns and tw: out[0] = twins.twins(*out[0], p=tw)
        if nm:
            I, m, V, p = s.window(pick(4 * nm), 16, zmin * torch.exp(torch.rand(4 * nm, device=d, generator=gen) * math.log(1 / zmin)), gen); ti = torch.arange(4, device=d).repeat(nm)[:, None, None].expand(-1, 16, 16).float()
            if tw: I, m, V, p, ti = twins.twins(I, m, V, p, ti, p=tw)
            p = p / p.sum((1, 2), keepdim=True).clamp_min(1e-9)
            def tile(x, n): a = x.reshape(nm, 2, 2, *x.shape[1:]); q = x.dim(); return torch.cat([torch.cat([a[:, r, c] for c in (0, 1)], -1) for r in (0, 1)], -2)
            out.append((tile(I, 16 * s.ps), tile(m, 16), tile(V, 16), tile(p, 16), tile(ti, 16)))
        I, m, V, p, t = (torch.cat(q) for q in zip(*out)); H = m.shape[1]; return s.tokens(I), m.permute(0, 1, 3, 4, 2).reshape(B, H, 1024, 2), V.reshape(B, H, 1024), p.reshape(B, 1024), t.reshape(B, 1024), I

    def view(s, idx, T, x0, y0, size, fl):
        """pixels of a window (source fractions) rendered as T x T tokens"""
        b, d, n = len(idx), s.dev, T * s.ps; t = (torch.arange(n, device=d) + .5) / n; tx = t[None] * (1 - fl[:, None]) + (1 - t)[None] * fl[:, None]; gx = (x0[:, None] + tx * size[:, None]) * 2 - 1; gy = (y0[:, None] + t[None] * size[:, None]) * 2 - 1
        return F.grid_sample(s.img[idx].to(d).permute(0, 3, 1, 2).float() / 255, torch.stack([gx[:, None].expand(b, n, n), gy[:, :, None].expand(b, n, n)], -1), mode='bicubic', padding_mode='border', align_corners=False)

    @torch.no_grad()
    def pairs(s, B, P, zr=(1.5, 3.0), mosaic=0.5):
        """student view (whole frame, or a half-size tile of a mosaic) and a teacher view of the same frame that is 1.5-3 x closer.
        -> student tokens, teacher tokens, student pokes, teacher pokes, and what is needed to carry a teacher mask to the student"""
        d = s.dev; r = lambda *q: torch.rand(*q, device=d); nm = int(round(B * mosaic)); pick = lambda n: s.all[torch.randint(0, len(s.all), (n,))]; idx = pick(B); I = s.view(idx, 32, *(torch.zeros(B, device=d),) * 2, torch.ones(B, device=d), torch.zeros(B, device=d)); off = torch.zeros(B, 2, device=d); span = torch.full((B,), 32.0, device=d)
        if nm:                                                                                        # the first nm students: the frame fills one tile (16 x 16 tokens)
            o = pick(4 * nm); slot = torch.randint(0, 4, (nm,)); o[torch.arange(nm) * 4 + slot] = idx[:nm]; z = torch.zeros(4 * nm, device=d); t = s.view(o, 16, z, z, z + 1, z).reshape(nm, 2, 2, 3, 16 * s.ps, 16 * s.ps); I[:nm] = torch.cat([torch.cat([t[:, a, b] for b in (0, 1)], -1) for a in (0, 1)], -2); off[:nm] = torch.stack([(slot % 2) * 16.0, (slot // 2) * 16.0], -1).to(d); span[:nm] = 16.0
        size = 1 / (zr[0] * torch.exp(r(B) * math.log(zr[1] / zr[0]))); x0 = r(B) * (1 - size); y0 = r(B) * (1 - size); fl = (r(B) < .5).float(); J = s.view(idx, 32, x0, y0, size, fl); u = s.tokens(torch.cat([I, J]))
        q = .15 + .7 * r(B, P, 2); px = x0[:, None] + q[..., 0] * size[:, None]; py = y0[:, None] + q[..., 1] * size[:, None]       # poke in source fractions, away from the border of the close view
        cs = lambda v, o_: (o_[:, None] + v * span[:, None]).floor(); sx = torch.minimum(cs(px, off[:, 0]), (off[:, 0] + span - 1)[:, None]); sy = torch.minimum(cs(py, off[:, 1]), (off[:, 1] + span - 1)[:, None]); ps = (sy * 32 + sx).long()
        fx = (sx + .5 - off[:, :1]) / span[:, None]; fy = (sy + .5 - off[:, 1:]) / span[:, None]                                         # centre of the student token, the same physical point for the teacher
        a = (fx - x0[:, None]) / size[:, None]; a = torch.where(fl[:, None] > 0, 1 - a, a); b = (fy - y0[:, None]) / size[:, None]; inn = (a > 0) & (a < 1) & (b > 0) & (b < 1); pt = ((b * 32).floor().clamp(0, 31) * 32 + (a * 32).floor().clamp(0, 31)).long()
        n = 4; c = (torch.arange(32 * n, device=d) + .5) / n; gx = (c[None] - off[:, :1]) / span[:, None]; gy = (c[None] - off[:, 1:]) / span[:, None]; inside = ((gx > 0) & (gx < 1))[:, None] & ((gy > 0) & (gy < 1))[:, :, None]; ga = (gx - x0[:, None]) / size[:, None]; ga = torch.where(fl[:, None] > 0, 1 - ga, ga); gb = (gy - y0[:, None]) / size[:, None]
        G = torch.stack([ga[:, None].expand(B, 32 * n, 32 * n), gb[:, :, None].expand(B, 32 * n, 32 * n)], -1) * 2 - 1; G = torch.where(inside[..., None], G, torch.full_like(G, 9.0)); left, right = (x0 > 1e-3), (x0 + size < 1 - 1e-3); left, right = torch.where(fl > 0, right, left), torch.where(fl > 0, left, right); edge = torch.stack([left, right, y0 > 1e-3, y0 + size < 1 - 1e-3], -1)
        return u[:B], u[B:], ps, pt, inn, G, edge

    @staticmethod
    def carry(M, G, edge):
        """teacher masks B,P,1024 -> coverage of the student tokens; valid = the region is not cut by an inner border of the close view"""
        B, P, _ = M.shape; m = M.reshape(B, P, 32, 32).float(); cut = (m[..., 0].amax(-1) > 0) & edge[:, None, 0] | (m[..., -1].amax(-1) > 0) & edge[:, None, 1] | (m[:, :, 0].amax(-1) > 0) & edge[:, None, 2] | (m[:, :, -1].amax(-1) > 0) & edge[:, None, 3]
        return F.avg_pool2d(F.grid_sample(m, G, mode='nearest', padding_mode='zeros', align_corners=False), 4).reshape(B, P, 1024), ~cut


class Aug8(Aug):
    """frames, or 2 x 2 / 4 x 4 mosaics of frames, so that moving things of all sizes occur; six looks at the same poke"""
    def tile(s, idx, n, smin):
        d = s.dev; m = len(idx); r = lambda *q: torch.rand(*q, device=d); H = s.y.shape[1]; size = torch.exp(r(m) * math.log(smin)); size = torch.where(r(m) < .4, torch.ones_like(size), size); fl = (r(m) < .5).float(); j = s.src[idx]; pw = s.pw[j].to(d); c = torch.multinomial(pw + 1e-9, 1)[:, 0]; cx, cy = (c % 32 + r(m)) / 32, (c // 32 + r(m)) / 32; x0 = (cx - size * (.15 + .7 * r(m))).clamp(min=0).minimum(1 - size); y0 = (cy - size * (.15 + .7 * r(m))).clamp(min=0).minimum(1 - size)
        def grid(k): t = (torch.arange(k, device=d) + .5) / k; tx = t[None] * (1 - fl[:, None]) + (1 - t)[None] * fl[:, None]; return torch.stack([(x0[:, None] + tx * size[:, None])[:, None].expand(m, k, k), (y0[:, None] + t[None] * size[:, None])[:, :, None].expand(m, k, k)], -1) * 2 - 1
        I = F.grid_sample(s.img[idx].to(d).permute(0, 3, 1, 2).float() / 255, grid(s.R), mode='bicubic', padding_mode='border', align_corners=False).clamp(0, 1); I = F.avg_pool2d(I, n) if n > 1 else I; y, v = s.y[j].to(d).float(), s.v[j].to(d).float(); f = F.grid_sample(torch.cat([y.permute(0, 1, 4, 2, 3).reshape(m, 2 * H, 64, 64), v], 1), grid(64), mode='nearest', padding_mode='border', align_corners=False); y = f[:, :2 * H].reshape(m, H, 2, 64, 64); y[:, :, 0] *= (1 - 2 * fl)[:, None, None, None]; v = f[:, 2 * H:]
        if n > 1: y, v = pool(y, v, n)
        p = F.grid_sample(pw.reshape(m, 1, 32, 32), F.avg_pool2d(grid(32).permute(0, 3, 1, 2), n).permute(0, 2, 3, 1) if n > 1 else grid(32), mode='nearest', align_corners=False)[:, 0]; return I, y, v, p

    @torch.no_grad()
    def batch8(s, B, P, zooms=ZO, modes=(.45, .35, .2), smin=.55, radius=3.0):
        d = s.dev; r = lambda *q: torch.rand(*q, device=d); H = s.y.shape[1]; nb = np.random.choice([1, 2, 4], B, p=modes); I = torch.zeros(B, 3, s.R, s.R, device=d); Y = torch.zeros(B, H, 2, 64, 64, device=d); V = torch.zeros(B, H, 64, 64, device=d); PW = torch.zeros(B, 32, 32, device=d); TI = torch.zeros(B, 64, 64, device=d)
        for n in (1, 2, 4):
            b = np.flatnonzero(nb == n)
            if not len(b): continue
            a, y, v, p = s.tile(s.mov[torch.randint(0, len(s.mov), (len(b) * n * n,))], n, smin); m = len(b); bt = torch.from_numpy(b).to(d)
            def asm(x): q = x.reshape(m, n, n, *x.shape[1:]); return torch.cat([torch.cat([q[:, i, k] for k in range(n)], -1) for i in range(n)], -2)
            p = p / p.sum((1, 2), keepdim=True).clamp_min(1e-9); I[bt], Y[bt], V[bt], PW[bt], TI[bt] = asm(a), asm(y), asm(v), asm(p), asm(torch.arange(n * n, device=d).repeat(m)[:, None, None].expand(-1, 64 // n, 64 // n).float())
        if getattr(s, 'detail', 0):                                                              # the whole picture holds less detail, the same for all its looks: longer side 128 pixels up to the size of the frames
            for i in range(B):
                n = int(round(128 * (s.R / 128) ** float(torch.rand(1))))
                if n < s.R and float(torch.rand(1)) < s.detail: I[i:i + 1] = F.interpolate(F.interpolate(I[i:i + 1], (n, n), mode='area'), (s.R, s.R), mode='bicubic', align_corners=False).clamp(0, 1)
        if getattr(s, 'twin', 0):                                                                # a copy of the moving thing beside it is another thing
            I, Y, V, q, TI = twins.twins(I, Y, V, PW.repeat_interleave(2, 1).repeat_interleave(2, 2), TI, p=s.twin, smax=880); PW = F.avg_pool2d(q[:, None], 2)[:, 0]
        y2, v2 = pool(Y, V, 2); mot = ((y2 ** 2).sum(2) / v2).max(1)[0] > 9.0; p0 = PW * mot; has = (p0.flatten(1).sum(1) > 0).float(); c = torch.multinomial(p0.flatten(1) + 1e-12, 1)[:, 0]; cx, cy = (c % 32).float() + r(B), (c // 32).float() + r(B); t2 = TI[:, ::2, ::2].flatten(1); tc = t2.gather(1, c[:, None])
        yy, xx = torch.meshgrid(torch.arange(32, device=d) + .5, torch.arange(32, device=d) + .5, indexing='ij'); near = ((xx.reshape(1, -1) - cx[:, None]).abs() < radius) & ((yy.reshape(1, -1) - cy[:, None]).abs() < radius) & (t2 == tc); sel = (near & mot.flatten(1)).float(); sel[torch.arange(B), c] += 1e-3; pt = torch.multinomial(sel, P, replacement=True); px, py = (pt % 32).float() + .05 + .9 * r(B, P), (pt // 32).float() + .05 + .9 * r(B, P)
        Yc, Vc = Y.permute(0, 1, 3, 4, 2).reshape(B, H, 4096, 2), V.reshape(B, H, 4096); ix = pt[:, None].expand(-1, H, -1); yp = y2.permute(0, 1, 3, 4, 2).reshape(B, H, 1024, 2).gather(2, ix[..., None].expand(-1, -1, -1, 2)); vp = v2.reshape(B, H, 1024).gather(2, ix); on = ((yp ** 2).sum(-1) / vp > 9.0).float(); dd = ((Yc[:, :, None] - yp[:, :, :, None]) ** 2).sum(-1); vs = Vc[:, :, None] + vp[..., None]; a2 = (Yc ** 2).sum(-1)[:, :, None]; S2 = (yp ** 2).sum(-1).clamp_min(1.0)[..., None]; v1 = Vc[:, :, None]
        llr = (((-dd / (2 * vs) - vs.log()) - torch.logaddexp(math.log(.5) - a2 / (2 * v1) - v1.log(), math.log(.5) - a2 / (2 * (v1 + S2)) - (v1 + S2).log())).clamp(-4, 4) * on[..., None]).sum(1).clamp(-6, 6); llr = torch.where(TI.flatten(1)[:, None] == tc[:, None], llr, torch.full_like(llr, -6.)); cell = (py * 2).long().clamp(0, 63) * 64 + (px * 2).long().clamp(0, 63); llr = gh.connect(llr, cell, 64, 64, it=96); m, cw = gh.soft(llr); maps = torch.cat([cw * m, cw, llr], 1).reshape(B, -1, 64, 64); lk = []
        for z in zooms:
            T = min(32, int(round(32 * z))); fs = T / (32 * z) if z >= 1 else 1.0; lo = lambda q: (q / 32 - fs / 2).clamp(0, 1 - fs); ox, oy = lo(cx), lo(cy)
            def g(k): t = (torch.arange(k, device=d) + .5) / k * fs; return torch.stack([(ox[:, None] + t[None])[:, None].expand(B, k, k), (oy[:, None] + t[None])[:, :, None].expand(B, k, k)], -1) * 2 - 1
            X = F.interpolate(I, (T * s.ps, T * s.ps), mode='area') if T * s.ps < s.R else F.grid_sample(I, g(T * s.ps), mode='bicubic', padding_mode='border', align_corners=False); q = F.avg_pool2d(F.grid_sample(maps, g(T * 4), mode='nearest', padding_mode='border', align_corners=False), 4).reshape(B, 3, P, T * T); a = (px / 32 - ox[:, None]) / fs * T; b = (py / 32 - oy[:, None]) / fs * T; zz = T / (32 * fs)
            lk.append(dict(zoom=zz, T=T, u=s.tokens(X), pk=b.long().clamp(0, T - 1) * T + a.long().clamp(0, T - 1), wm=q[:, 0], w=q[:, 1], llr=q[:, 2], win=torch.stack([ox, oy, torch.full_like(ox, fs), torch.full_like(ox, fs)], -1)[:, None].expand(B, P, 4), tot=torch.maximum((cw * m).sum(-1) * zz ** 2 / 4, q[:, 0].sum(-1)), edge=torch.stack([oy > 1e-4, oy < 1 - fs - 1e-4, ox > 1e-4, ox < 1 - fs - 1e-4], -1).float()[:, None].expand(B, P, 4), img=X))
        return lk, (on.sum(1) > 0).float() * has[:, None], nb


def pool(y, v, n):
    """weighted pooling of motion cells: y m,H,2,h,w ; v m,H,h,w"""
    m, H, _, h, w_ = y.shape; w = 1 / v.clamp_min(1e-3); W = F.avg_pool2d(w, n); mu = F.avg_pool2d((y * w[:, :, None]).reshape(m, 2 * H, h, w_), n).reshape(m, H, 2, h // n, w_ // n) / W[:, :, None]; up = mu.repeat_interleave(n, -1).repeat_interleave(n, -2); return mu, 1 / W + F.avg_pool2d(((y - up) ** 2).mean(2) * w, n) / W
