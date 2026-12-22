"""Regions of different looks lined up: IoU between every (look, prefix) and every other (look, prefix) of the same poke, over the whole
frame. Training-free test: does the value of a region get better when the values of nearly identical regions in other looks are averaged?
usage: overlap8.py S READER SETS"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F


def raster(shell, win, grid, K, cells=48):
    """shell: B,L,1024 uint8 (token -> prefix index, 255 = none), win: B,L,4 (x0,y0,w,h in fractions), grid: L,2 -> masks B, L*K, cells^2"""
    B, L, _ = shell.shape; dev = shell.device; c = (torch.arange(cells, device=dev) + .5) / cells; out = []
    for l in range(L):
        th, tw = int(grid[l][0]), int(grid[l][1]); x = (c[None] - win[:, l, :1]) / win[:, l, 2:3] * tw; y = (c[None] - win[:, l, 1:2]) / win[:, l, 3:4] * th
        ok = ((y >= 0) & (y < th))[:, :, None] & ((x >= 0) & (x < tw))[:, None]; ix = (y.long().clamp(0, th - 1)[:, :, None] * tw + x.long().clamp(0, tw - 1)[:, None]).reshape(B, -1)
        s = shell[:, l].long().gather(1, ix); s = torch.where(ok.reshape(B, -1) & (s < K), s, torch.full_like(s, K)); out.append(s)
    s = torch.stack(out, 1); M = torch.zeros(B, L, K + 1, cells * cells, device=dev).scatter_(2, s[:, :, None], 1.0)[:, :, :K].cumsum(2); return M.reshape(B, L * K, -1)


def overlap(M):
    """-> IoU between all regions, B, R, R"""
    i = M @ M.transpose(1, 2); a = M.sum(-1); return i / (a[:, :, None] + a[:, None] - i).clamp_min(1e-6)


if __name__ == '__main__':
    S, name, sets = sys.argv[1], sys.argv[2], sys.argv[3].split(','); torch.cuda.set_per_process_memory_fraction(.3); dev = 'cuda'
    for st in sets:
        f = np.load(f'{S}/r4/looks/c8_{st}_{name}.npz'); d = {k: f[k] for k in ('q', 'w', 'iou', 'shell', 'win', 'grid', 'zoom')}; n, L, K = d['q'].shape; R = {}
        for a in range(0, n, 32):
            j = slice(a, min(a + 32, n)); T = lambda k: torch.from_numpy(d[k][j]).to(dev); O = overlap(raster(T('shell'), T('win').float(), d['grid'], K)); cut = (T('w')[..., -1] > 0).reshape(O.shape[0], -1); lg = T('q').float().reshape(O.shape[0], -1); q = torch.sigmoid(lg); I = T('iou').float()[:, :, 0].reshape(O.shape[0], -1); B = len(q); bar = cut.float() * 100; same = torch.eye(L, device=dev).repeat_interleave(K, 0).repeat_interleave(K, 1)[None]
            def put(nm, s): R.setdefault(nm, []).append(I.gather(1, (s - bar).argmax(1, keepdim=True))[:, 0].cpu().numpy())
            put('own q', q)
            for tau in (.05, .1, .2): w = torch.exp(-(1 - O) / tau) * (1 - cut.float())[:, None]; put(f'same region averaged, tau {tau}', (w * q[:, None]).sum(-1) / w.sum(-1).clamp_min(1e-9)); wl = w * (1 / K); put(f'  log-odds, tau {tau}', (w * lg[:, None]).sum(-1) / w.sum(-1).clamp_min(1e-9))
            for tau in (.05, .1): # one vote per look: best matching region of every look
                m = O.reshape(B, L * K, L, K); v, ix = m.max(-1); qq = lg[:, None].expand(-1, L * K, -1).reshape(B, L * K, L, K).gather(3, ix[..., None])[..., 0]; w = torch.exp(-(1 - v) / tau); put(f'one vote per look, tau {tau}', (w * qq).sum(-1) / w.sum(-1).clamp_min(1e-9))
            for t in (4., 8., 16.): p = torch.softmax(t * lg - bar, -1); put(f'minimum Bayes risk, temp {t:g}', (O * p[:, None]).sum(-1))
            for t, g in ((8., .5), (8., 1.)): p = torch.softmax(t * lg - bar, -1); put(f'q + {g} x Bayes risk, temp {t:g}', q + g * (O * p[:, None]).sum(-1))
        print(st, 'pokes', n, 'oracle', d['iou'][:, :, 0].max((1, 2)).mean().round(4))
        for k, v in R.items(): print(f'   {k:38s} {np.concatenate(v).mean():.4f}')
