"""Scale-free training batches: the same motion seen at very different object sizes.
 single (zoom in):  one window of an anchor, object area x 1 .. 6
 mosaic (zoom out): 2 x 2 tiles of different clips, object area x 0.25 .. 1 (tokens of another tile never move with the poke)
Frozen tokens are computed on the fly, motion is re-pooled from 64 x 64 cells (camera motion removed on the full frame)."""
import os, math, numpy as np, torch, torch.nn.functional as F
import data4

KTOL2 = 2.0


def cells(S, p, dev='cuda', ktol=KTOL2):
    """residual motion and variance on the 64x64 cells of every usable anchor of a part (cached)"""
    f = f'{S}/r4/k400/{p}_cells.pt'
    if os.path.exists(f): return torch.load(f, map_location='cpu', weights_only=False)
    z = np.load(f'{S}/r4/k400/{p}_meta.npz'); ok = np.flatnonzero(z['ok']); fl = np.load(f'{S}/r4/k400/{p}_flow.npy', mmap_mode='r'); B32 = data4.smooth_basis(32, 32, 2, 2, dev); Y, V, PW = [], [], []
    yy, xx = torch.meshgrid((torch.arange(64.) - .5) / 2, (torch.arange(64.) - .5) / 2, indexing='ij'); px, py = xx.reshape(-1), yy.reshape(-1); c = [torch.ones_like(px), (px - 15.5) / 16, (py - 15.5) / 16]        # the same basis at cell centres
    for l in range(2):
        for k in range(2):
            if k or l: c.append(torch.cos(math.pi * (px + .5) * k / 32) * torch.cos(math.pi * (py + .5) * l / 32))
    B64 = torch.stack(c, -1).to(dev)
    for a in range(0, len(ok), 128):
        g = torch.from_numpy(fl[ok[a:a + 128]].astype(np.float32)).to(dev); b, H = g.shape[:2]; g = g.reshape(b * H, 64, 64, 4).permute(0, 3, 1, 2); w = g[:, 3:] + 1e-3; o = F.avg_pool2d(g[:, 3:], 2).flatten(1); m = (F.avg_pool2d(g[:, :2] * w, 2) / F.avg_pool2d(w, 2)).flatten(2).transpose(1, 2); good = (o >= .5) & (m.norm(dim=-1) < 20)
        wt = good.float(); eye = 1e-4 * torch.eye(B32.shape[1], device=dev)
        for _ in range(8):
            Bw = B32[None] * wt[..., None]; X = torch.linalg.solve(Bw.transpose(1, 2) @ B32 + eye, Bw.transpose(1, 2) @ m); rn = (m - B32 @ X).norm(dim=-1); sc = (1.4826 * torch.where(good, rn, torch.full_like(rn, float('nan'))).nanmedian(-1)[0]).nan_to_num(1.0).clamp_min(.02); wt = good.float() / (1 + (rn / (2.5 * sc[:, None])) ** 2)
        y = g[:, :2].flatten(2).transpose(1, 2) - B64 @ X; tol = (ktol * sc).pow(2).clamp_min(data4.R0); bad = (g[:, 3].flatten(1) < .5) | (y.norm(dim=-1) > 25); cutp = good.float().mean(-1) < .5
        v = g[:, 2].flatten(1).clamp(0, 25) + tol[:, None] + data4.RBAD * bad.float() + 1e4 * cutp[:, None].float(); Y.append(y.clamp(-30, 30).reshape(b, H, 64, 64, 2).half().cpu()); V.append(v.reshape(b, H, 64, 64).half().cpu())
        yt = F.avg_pool2d(y.transpose(1, 2).reshape(-1, 2, 64, 64), 2); vt = F.avg_pool2d(v.reshape(-1, 1, 64, 64), 2)[:, 0]; mot = ((yt ** 2).sum(1) / vt).reshape(b, H, 1024).max(1)[0] > 12.0; PW.append(torch.from_numpy(np.stack([data4.component_weight(q, 32, 32) for q in mot.cpu().numpy()])))
    d = dict(y=torch.cat(Y), v=torch.cat(V), pw=torch.cat(PW), clip=z['clip'][ok], ok=ok); torch.save(d, f + f'.{os.getpid()}'); os.replace(f + f'.{os.getpid()}', f); return d


class Aug:
    def __init__(s, S, parts, dev='cuda', held=False, shuffle=False, maxclips=None):
        import timm, safetensors.torch as st
        s.dev = dev; C = [cells(S, p) for p in parts]; s.y = torch.cat([c['y'] for c in C]); s.v = torch.cat([c['v'] for c in C]); s.pw = torch.cat([c['pw'] for c in C]); s.clip = np.concatenate([c['clip'] + 100000 * int(p[1:]) for c, p in zip(C, parts)])
        s.img = torch.cat([torch.from_numpy(np.load(f'{S}/r4/k400/{p}_img.npy', mmap_mode='r')[c['ok']]) for c, p in zip(C, parts)]); ho = s.clip % 20 == 0; keep = ho if held else ~ho
        if maxclips: u = np.unique(s.clip[keep]); u = np.random.default_rng(11).permutation(u)[:maxclips]; keep = keep & np.isin(s.clip, u)
        s.src = torch.arange(len(s.y))                                                              # which anchor the motion is read from
        if shuffle: r = np.random.default_rng(5); q = np.flatnonzero(keep); p_ = r.permutation(q); s.src[torch.from_numpy(q)] = torch.from_numpy(p_)
        mv = (s.pw.sum(1) > 0)[s.src].numpy(); s.mov = torch.from_numpy(np.flatnonzero(keep & mv)); s.all = torch.from_numpy(np.flatnonzero(keep)); s.nclips = len(np.unique(s.clip[keep]))
        m = timm.create_model('vit_small_patch14_reg4_dinov2.lvd142m', pretrained=False, dynamic_img_size=True, num_classes=0); m.load_state_dict(st.load_file(S + '/data/dinov2_vits14_reg4.safetensors')); s.vit = m.to(dev).eval(); s.npre = m.num_prefix_tokens
        s.mean = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; s.std = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]

    @torch.no_grad()
    def tokens(s, x):
        return F.normalize(s.vit.forward_features((x.clamp(0, 1) - s.mean) / s.std)[:, s.npre:].float(), dim=-1)

    def window(s, idx, T, zoom, gen=None):
        """T x T tokens showing a window of anchor idx; zoom = tokens per base token. -> image, motion, variance, poke weights"""
        b = len(idx); d = s.dev; rnd = lambda *q: torch.rand(*q, device=d, generator=gen); size = (T / (32.0 * zoom)).clamp(max=1.0); x0 = rnd(b) * (1 - size); y0 = rnd(b) * (1 - size); fl = (rnd(b) < .5).float() if gen is None else torch.zeros(b, device=d); im = s.img[idx].to(d).permute(0, 3, 1, 2).float() / 255
        def grid(n):
            t = (torch.arange(n, device=d) + .5) / n; tx = t[None] * (1 - fl[:, None]) + (1 - t)[None] * fl[:, None]; gx = (x0[:, None] + tx * size[:, None]) * 2 - 1; gy = (y0[:, None] + t[None] * size[:, None]) * 2 - 1; return torch.stack([gx[:, None].expand(b, n, n), gy[:, :, None].expand(b, n, n)], -1)
        I = F.grid_sample(im, grid(T * 14), mode='bicubic', padding_mode='border', align_corners=False); j = s.src[idx]; y, v = s.y[j].to(d).float(), s.v[j].to(d).float(); H = y.shape[1]; g = grid(2 * T); f = torch.cat([y.permute(0, 1, 4, 2, 3).reshape(b, 2 * H, 64, 64), v], 1); f = F.grid_sample(f, g, mode='nearest', padding_mode='border', align_corners=False)
        w = 1 / f[:, 2 * H:].clamp_min(1e-3); yy = f[:, :2 * H].reshape(b, H, 2, 2 * T, 2 * T); W = F.avg_pool2d(w, 2); m = F.avg_pool2d((yy * w[:, :, None]).reshape(b, 2 * H, 2 * T, 2 * T), 2).reshape(b, H, 2, T, T) / W[:, :, None]; sp = F.avg_pool2d((((yy - m.reshape(b * H, 2, T, T).repeat_interleave(2, 2).repeat_interleave(2, 3).reshape(b, H, 2, 2 * T, 2 * T)) ** 2).mean(2) * w), 2) / W; V = 1 / W + sp
        pw = F.grid_sample(s.pw[j].to(d).reshape(b, 1, 32, 32), grid(T), mode='nearest', align_corners=False)[:, 0]; mot = ((m ** 2).sum(2) / V).max(1)[0] > 9.0; return I, m, V, pw * mot

    @torch.no_grad()
    def batch(s, B, mosaic=0.5, zmax=2.5, zmin=0.5, gen=None):
        """-> tokens B,1024,384 ; y B,H,1024,2 ; v B,H,1024 ; poke weights B,1024 ; tile id B,1024"""
        d = s.dev; nm = int(round(B * mosaic)); ns = B - nm; pick = lambda n: s.mov[torch.randint(0, len(s.mov), (n,), generator=None if gen is None else torch.Generator().manual_seed(int(torch.randint(0, 2**31, (1,), device=d, generator=gen))))]; out = []
        if ns: out.append((*s.window(pick(ns), 32, torch.exp(torch.rand(ns, device=d, generator=gen) * math.log(zmax)), gen), torch.zeros(ns, 32, 32, device=d)))
        if nm:
            I, m, V, p = s.window(pick(4 * nm), 16, zmin * torch.exp(torch.rand(4 * nm, device=d, generator=gen) * math.log(1 / zmin)), gen); p = p / p.sum((1, 2), keepdim=True).clamp_min(1e-9)
            def tile(x, n): a = x.reshape(nm, 2, 2, *x.shape[1:]); q = x.dim(); return torch.cat([torch.cat([a[:, r, c] for c in (0, 1)], -1) for r in (0, 1)], -2)
            out.append((tile(I, 224), tile(m, 16), tile(V, 16), tile(p, 16), tile(torch.arange(4, device=d).repeat(nm)[:, None, None].expand(-1, 16, 16).float(), 16)))
        I, m, V, p, t = (torch.cat(q) for q in zip(*out)); H = m.shape[1]; return s.tokens(I), m.permute(0, 1, 3, 4, 2).reshape(B, H, 1024, 2), V.reshape(B, H, 1024), p.reshape(B, 1024), t.reshape(B, 1024), I

    def view(s, idx, T, x0, y0, size, fl):
        """pixels of a window (source fractions) rendered as T x T tokens"""
        b, d, n = len(idx), s.dev, T * 14; t = (torch.arange(n, device=d) + .5) / n; tx = t[None] * (1 - fl[:, None]) + (1 - t)[None] * fl[:, None]; gx = (x0[:, None] + tx * size[:, None]) * 2 - 1; gy = (y0[:, None] + t[None] * size[:, None]) * 2 - 1
        return F.grid_sample(s.img[idx].to(d).permute(0, 3, 1, 2).float() / 255, torch.stack([gx[:, None].expand(b, n, n), gy[:, :, None].expand(b, n, n)], -1), mode='bicubic', padding_mode='border', align_corners=False)

    @torch.no_grad()
    def pairs(s, B, P, zr=(1.5, 3.0), mosaic=0.5):
        """student view (whole frame, or a half-size tile of a mosaic) and a teacher view of the same frame that is 1.5-3 x closer.
        -> student tokens, teacher tokens, student pokes, teacher pokes, and what is needed to carry a teacher mask to the student"""
        d = s.dev; r = lambda *q: torch.rand(*q, device=d); nm = int(round(B * mosaic)); pick = lambda n: s.all[torch.randint(0, len(s.all), (n,))]; idx = pick(B); I = s.view(idx, 32, *(torch.zeros(B, device=d),) * 2, torch.ones(B, device=d), torch.zeros(B, device=d)); off = torch.zeros(B, 2, device=d); span = torch.full((B,), 32.0, device=d)
        if nm:                                                                                        # the first nm students: the frame fills one tile (16 x 16 tokens)
            o = pick(4 * nm); slot = torch.randint(0, 4, (nm,)); o[torch.arange(nm) * 4 + slot] = idx[:nm]; z = torch.zeros(4 * nm, device=d); t = s.view(o, 16, z, z, z + 1, z).reshape(nm, 2, 2, 3, 224, 224); I[:nm] = torch.cat([torch.cat([t[:, a, b] for b in (0, 1)], -1) for a in (0, 1)], -2); off[:nm] = torch.stack([(slot % 2) * 16.0, (slot // 2) * 16.0], -1).to(d); span[:nm] = 16.0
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
