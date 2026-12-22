"""Training evidence on the GPU: frozen tokens + residual motion (camera removed) per anchor and horizon."""
import os, math, numpy as np, torch, torch.nn.functional as F
from scipy import ndimage

R0, RBAD, KTOL = 0.04, 25.0, 3.0


def smooth_basis(gh, gw, ky=2, kx=2, dev='cpu'):
    yy, xx = torch.meshgrid(torch.arange(gh).float(), torch.arange(gw).float(), indexing='ij'); px, py = xx.reshape(-1), yy.reshape(-1); c = [torch.ones_like(px), (px - (gw - 1) / 2) / 16, (py - (gh - 1) / 2) / 16]
    for l in range(ky):
        for k in range(kx):
            if k or l: c.append(torch.cos(math.pi * (px + .5) * k / gw) * torch.cos(math.pi * (py + .5) * l / gh))
    return torch.stack(c, -1).to(dev)


def robust_residual(y, ok, B, iters=8):
    """Batched version of geval.robust_fit: y b,N,2; ok b,N -> residual motion, bulk scale."""
    w = ok.float(); eye = 1e-4 * torch.eye(B.shape[1], device=y.device)
    for _ in range(iters):
        Bw = B[None] * w[..., None]; X = torch.linalg.solve(Bw.transpose(1, 2) @ B + eye, Bw.transpose(1, 2) @ y); res = y - B @ X; rn = res.norm(dim=-1)
        sc = (1.4826 * torch.where(ok, rn, torch.full_like(rn, float('nan'))).nanmedian(-1)[0]).nan_to_num(1.0).clamp_min(0.02); w = ok.float() / (1 + (rn / (2.5 * sc[:, None])) ** 2)
    return res, sc


def component_weight(mov, gh, gw):
    """every connected moving region gets the same chance to be poked, whatever its size (regions of < 4 tokens are dropped)"""
    lab, n = ndimage.label(mov.reshape(gh, gw)); lab = lab.reshape(-1); w = np.zeros(gh * gw, np.float32)
    if n:
        c = np.bincount(lab, minlength=n + 1); good = (c >= 4); good[0] = False; w = np.where(good[lab], 1.0 / np.maximum(c[lab], 1), 0).astype(np.float32)
    return w


def k400(prefixes, dev='cuda', maxn=None, kx=2, ky=2):
    """-> dict(feat [n,1024,384] half on cpu, y [n,H,1024,2], v [n,H,1024], pw [n,1024] poke weights) keeping usable anchors"""
    FE, Y, V, PW, CL = [], [], [], [], []; B = smooth_basis(32, 32, ky, kx, dev)
    for pi, p in enumerate(prefixes):
        z = np.load(p + '_meta.npz'); ok = np.flatnonzero(z['ok']); ok = ok[:maxn] if maxn else ok; fl = np.load(p + '_flow.npy', mmap_mode='r'); fe = np.load(p + '_feat.npy', mmap_mode='r'); clip = z['clip']
        for a in range(0, len(ok), 256):
            ii = ok[a:a + 256]; f = torch.from_numpy(fl[ii].astype(np.float32)).to(dev); b, H = f.shape[:2]; f = f.reshape(b * H, 64, 64, 4).permute(0, 3, 1, 2)
            o = F.avg_pool2d(f[:, 3:], 2); wc = f[:, 3:] + 1e-3; m = F.avg_pool2d(f[:, :2] * wc, 2) / F.avg_pool2d(wc, 2)
            va = F.avg_pool2d((f[:, 2:3] + ((f[:, :2] - F.interpolate(m, scale_factor=2)) ** 2).mean(1, keepdim=True)) * wc, 2) / F.avg_pool2d(wc, 2)
            m = m.flatten(2).transpose(1, 2); va = va.flatten(1); good = (o.flatten(1) >= 0.5) & (m.norm(dim=-1) < 20); res, sc = robust_residual(m, good, B)
            cutp = good.float().mean(-1) < 0.5; tol = (KTOL * sc).pow(2).clamp_min(R0); v = va.clamp(0, 25) + tol[:, None] + RBAD * (~good).float() + 1e4 * cutp[:, None].float()
            Y.append(res.reshape(b, H, 1024, 2).half().cpu()); V.append(v.reshape(b, H, 1024).float().cpu())
            mot = ((res ** 2).sum(-1) / v).reshape(b, H, 1024).max(1)[0] > 12.0; mot = mot.cpu().numpy(); PW.append(torch.from_numpy(np.stack([component_weight(x, 32, 32) for x in mot])))
            FE.append(torch.from_numpy(np.ascontiguousarray(fe[ii])).reshape(b, 1024, 384)); CL.append(clip[ii] + 100000 * pi)
    return dict(feat=torch.cat(FE), y=torch.cat(Y).float(), v=torch.cat(V), pw=torch.cat(PW), clip=np.concatenate(CL), gh=32, gw=32)


def davis(KK, split='train', dev='cuda'):
    """RAFT evidence of the previous rounds (one horizon, 0.17 s) with the same camera removal."""
    FE, Y, V, PW, CL = [], [], [], [], []; B = smooth_basis(18, 32, 2, 2, dev)
    for vi, v in enumerate(l.strip() for l in open(f'{KK}/data/DAVIS/ImageSets/2017/{split}.txt')):
        z = np.load(f'{KK}/data/flow2/{v}.npz'); f = np.load(f'{KK}/data/feat/{v}.npz')['feat'][z['t']]; y = torch.from_numpy(z['y'].astype(np.float32)).to(dev); va = torch.from_numpy(z['var'].astype(np.float32)).mean(-1).to(dev)
        bad = torch.from_numpy((z['cosw'].astype(np.float32) < 0.5) | ~z['inb']).to(dev) | (y.norm(dim=-1) > 20) | ~torch.isfinite(y).all(-1); y = torch.nan_to_num(y).clamp(-20, 20); va = torch.nan_to_num(va).clamp(0, 25)
        res, sc = robust_residual(y, ~bad, B); r = va + (KTOL * sc).pow(2).clamp_min(R0)[:, None] + RBAD * bad.float()
        mot = ((res ** 2).sum(-1) / r > 12.0).cpu().numpy(); PW.append(torch.from_numpy(np.stack([component_weight(x, 18, 32) for x in mot]))); Y.append(res[:, None].cpu()); V.append(r[:, None].cpu())
        FE.append(torch.from_numpy(f).reshape(len(f), 576, 384)); CL.append(np.full(len(f), vi))
    return dict(feat=torch.cat(FE), y=torch.cat(Y), v=torch.cat(V), pw=torch.cat(PW), clip=np.concatenate(CL), gh=18, gw=32)


class Sets:
    """Scoring: one prefix per poke -> exact IoU, aligned with the original poke list."""

    def __init__(s, path, names=('spelke_dev', 'davis_train'), dev='cuda'):
        s.d = {}; s.dev = dev
        for n in names:
            z = np.load(f'{path}/{n}.npz'); s.d[n] = {k: z[k] for k in z.files}

    def run(s, n, fn, key='cov', bs=16):
        """fn(u, gh, gw, pokes) -> (Growth, score B,P,K): IoU of the best-scored prefix, the curve, and the choice"""
        z = s.d[n]; gh, gw = z['feat'].shape[1:3]; m = int((z['ix'] >= 0).sum()); out = np.zeros(m, np.float32); orc = np.zeros(m, np.float32); kk = np.zeros(m, int); alt = {k: np.zeros(m, np.float32) for k in ('grp',) if k in z}
        for a in range(0, len(z['feat']), bs):
            u = F.normalize(torch.from_numpy(z['feat'][a:a + bs]).to(s.dev).float(), dim=-1).reshape(-1, gh * gw, z['feat'].shape[-1]); pk = torch.from_numpy(z['poke'][a:a + bs]).to(s.dev); ix = z['ix'][a:a + bs]; nn_ = max(1, int((ix >= 0).sum(1).max())); ix = ix[:, :nn_]
            with torch.no_grad(): gr, q = fn(u, gh, gw, pk[:, :nn_]); b = q.argmax(-1, keepdim=True); I = gr.mask_iou(torch.from_numpy(z['cov'][a:a + bs, :nn_]).to(s.dev).float())
            g = ix >= 0; out[ix[g]] = I.gather(2, b)[..., 0].cpu().numpy()[g]; orc[ix[g]] = I.max(-1)[0].cpu().numpy()[g]; kk[ix[g]] = gr.ks[b[..., 0]].cpu().numpy()[g]
            for k in alt: alt[k][ix[g]] = gr.mask_iou(torch.from_numpy(z[k][a:a + bs, :nn_]).to(s.dev).float()).gather(2, b)[..., 0].cpu().numpy()[g]
        return dict(iou=out, oracle=orc, k=kk, **alt)


def load_k400(S, parts, maxn=None, dev='cuda'):
    """cached evidence per part (camera removal done once)"""
    out = []
    for p in parts:
        f = f'{S}/r4/k400/{p}_ev.pt'
        if not os.path.exists(f):
            d = k400([f'{S}/r4/k400/{p}'], dev); torch.save({k: v for k, v in d.items() if k != 'feat'}, f + f'.{os.getpid()}'); os.replace(f + f'.{os.getpid()}', f)
        d = torch.load(f, map_location='cpu', weights_only=False); ok = np.flatnonzero(np.load(f'{S}/r4/k400/{p}_meta.npz')['ok']); fe = np.load(f'{S}/r4/k400/{p}_feat.npy', mmap_mode='r'); m = maxn or len(ok)
        d['feat'] = torch.from_numpy(np.asarray(fe[ok[:m]])).reshape(-1, 1024, 384); d = {k: (v[:m] if hasattr(v, '__len__') else v) for k, v in d.items()}; d['clip'] = d['clip'] + 100000 * int(p[1:]) if p[1:].isdigit() else d['clip']; out.append(d)
    return {k: (torch.cat([o[k] for o in out]) if torch.is_tensor(out[0][k]) else np.concatenate([o[k] for o in out]) if isinstance(out[0][k], np.ndarray) else out[0][k]) for k in out[0]}
