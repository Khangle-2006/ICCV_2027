"""Grow-and-halt predictor on frozen tokens (batched, GPU).

poke p  ->  GROW   one linear solve on a spring network built from frozen-token affinity gives every token its response to the
                   poke; sorting the response turns the image into a sequence, cut into K log-spaced "shells"
        ->  PREDICT a small transformer reads the shells; the state after shell k describes the prefix region S_k
        ->  HALT   for all prefixes in parallel: predicted agreement q_k of S_k with the thing that would move
Training signal: motion only. Every token gets the log-likelihood ratio "moves with p" / "does not", from flow after camera
removal; the target of prefix k is its soft IoU with that evidence, known for all k at once by cumulative sums."""
import math
import torch, torch.nn as nn, torch.nn.functional as F

if torch.cuda.is_available(): torch.backends.cuda.preferred_linalg_library('cusolver')      # the MAGMA path of torch 2.2 crashes here (illegal memory access)
_C = {}


def grid_pos(gh, gw, dev):
    yy, xx = torch.meshgrid(torch.arange(gh, device=dev).float(), torch.arange(gw, device=dev).float(), indexing='ij')
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], -1)


def geom(gh, gw, sigma, dev):
    key = (gh, gw, sigma, str(dev))
    if key not in _C:
        pos = grid_pos(gh, gw, dev); D2 = torch.cdist(pos, pos) ** 2; G = torch.exp(-D2 / (2 * sigma ** 2)); G.fill_diagonal_(0); G[G < 1e-6] = 0
        a, b = torch.where((D2 > 0.5) & (D2 < 2.5)); k = a < b; e8 = (a[k], b[k])
        a, b = torch.where((D2 > 0.5) & (D2 < 9.5)); k = a < b; e3 = (a[k], b[k])
        bd = ((pos[:, 0] < .5) | (pos[:, 0] > gw - 1.5) | (pos[:, 1] < .5) | (pos[:, 1] > gh - 1.5)).float()
        _C[key] = dict(pos=pos, G=G, e8=e8, e3=e3, border=bd)
    return _C[key]


def checkpoints(N, K, dev, frac=0.9):
    return torch.unique(torch.round(torch.logspace(0, math.log10(frac * N), K, device=dev, dtype=torch.double)).long())


def springs(u, g, beta):
    return torch.exp(beta * (u @ u.transpose(1, 2) - 1)) * g['G']


def respond(W, pokes, rho):
    """W: B,N,N; pokes: B,P. Response R[b,p,j] = G_jp / G_pp, G = (Laplacian(W) + rho)^-1"""
    B, N, _ = W.shape; Wd = W.double(); rho = rho.double() if torch.is_tensor(rho) else torch.full((B, N), float(rho), device=W.device, dtype=torch.double)
    L = torch.linalg.cholesky(torch.diag_embed(Wd.sum(-1) + rho) - Wd)
    E = torch.zeros(B, N, pokes.shape[1], device=W.device, dtype=torch.double).scatter_(1, pokes[:, None, :], 1.0)
    X = torch.cholesky_solve(E, L); d = X.gather(1, pokes[:, None, :]); return (X / d).transpose(1, 2).float().clamp_min(1e-12)


class Growth:
    """Everything that depends only on the frozen tokens, the springs and the pokes: order, shells, prefix curves."""

    def __init__(s, u, gh, gw, pokes, K=56, beta=10.0, sigma=2.0, rho=0.01, W=None, R=None, pad=False):
        dev = u.device; s.gh, s.gw, s.N = gh, gw, gh * gw; B, N, _ = u.shape; P = pokes.shape[1]; g = geom(gh, gw, sigma, dev); s.g = g
        s.pokes = pokes; s.W = springs(u, g, beta) if W is None else W; s.R = respond(s.W, pokes, rho) if R is None else R
        Rs = s.R.scatter(2, pokes[:, :, None], 2.0); s.order = torch.argsort(Rs, dim=-1, descending=True, stable=True)
        s.ks = checkpoints(N, K, dev); s.ks = torch.cat([s.ks, s.ks[-1:].expand(K - len(s.ks))]) if pad and len(s.ks) < K else s.ks   # padding = repeated last prefix
        s.K = len(s.ks); rank = torch.empty_like(s.order).scatter_(2, s.order, torch.arange(N, device=dev).expand(B, P, N)); s.rank = rank
        s.shell = torch.searchsorted(s.ks, rank.contiguous() + 1)                         # 0..K (K = never reached)
        s.u = u

    def one_hot(s):
        B, P, N = s.shell.shape; M = torch.zeros(B, P, s.K + 1, N, device=s.u.device); M.scatter_(2, s.shell[:, :, None, :], 1.0); return M[:, :, :s.K]

    def prefix(s, x):
        """sum over every prefix of a per-token quantity. x: B,P,N -> B,P,K"""
        B, P, N = s.shell.shape; o = torch.zeros(B, P, s.K + 1, device=x.device, dtype=x.dtype).scatter_add_(2, s.shell, x); return o[:, :, :s.K].cumsum(2)

    def cut(s, e, w):
        """sum of edge weights across the boundary of every prefix. w: B,E"""
        a, b = s.shell[:, :, e[0]], s.shell[:, :, e[1]]; lo, hi = torch.minimum(a, b), torch.maximum(a, b); B, P, _ = lo.shape; ww = w[:, None].expand(B, P, -1)
        z = torch.zeros(B, P, s.K + 1, device=w.device, dtype=w.dtype); z.scatter_add_(2, lo, ww); z.scatter_add_(2, hi, -ww); return z[:, :, :s.K].cumsum(2)

    def curves(s):
        """Per prefix: how the response, the boundary and the content change as the region grows. B,P,K,F"""
        u, g, ks = s.u, s.g, s.ks.float(); B, P, N = s.shell.shape; M = s.one_hot(); n = M.sum(-1).clamp_min(1); lk = ks.log()
        logR = s.R.clamp_min(1e-12).log(); kth = s.order[:, :, s.ks - 1]; lr = logR.gather(2, kth)
        nx = torch.cat([lr[:, :, 1:], lr[:, :, -1:]], 2); c8 = (u[:, g['e8'][0]] * u[:, g['e8'][1]]).sum(-1); nb = s.cut(g['e8'], torch.ones_like(c8)); con = s.cut(g['e8'], 1 - c8) / nb.clamp_min(1)
        # sharpest and weakest parts of the boundary matter as much as its mean
        leak = s.cut(g['e8'], torch.exp(10 * (c8 - 1))) / nb.clamp_min(1)
        w3 = s.W[:, g['e3'][0], g['e3'][1]]; vol = s.prefix(s.W.sum(-1)[:, None].expand(B, P, N)); cv = s.cut(g['e3'], w3) / vol.clamp_min(1e-6)
        cp = torch.einsum('bnc,bpc->bpn', u, u.gather(1, s.pokes[:, :, None].expand(-1, -1, u.shape[-1])))
        sh_cp = torch.einsum('bpkn,bpn->bpk', M, cp) / n
        su = torch.einsum('bpkn,bnc->bpkc', M, u); pu = su.cumsum(2); pn = pu.norm(dim=-1).clamp_min(1e-6); coh = pn / ks
        prev = torch.cat([pu[:, :, :1], pu[:, :, :-1]], 2); sim = (su / n[..., None] * F.normalize(prev, dim=-1)).sum(-1)
        pos = g['pos']; cen = torch.einsum('bpkn,nc->bpkc', M, pos).cumsum(2) / ks[:, None]; sq = torch.einsum('bpkn,n->bpk', M, (pos ** 2).sum(-1)).cumsum(2) / ks
        off = (cen - pos[s.pokes][:, :, None]).norm(dim=-1) / ks.sqrt(); spread = (sq - (cen ** 2).sum(-1)).clamp_min(0).sqrt() / ks.sqrt()
        brd = torch.einsum('bpkn,n->bpk', M, g['border']).cumsum(2) / ks.sqrt()
        glob = u.mean(1); gs = (F.normalize(pu, dim=-1) * F.normalize(N * glob[:, None, None] - pu, dim=-1)).sum(-1)      # similarity of the region and the rest
        f = [lr / 6, (lr - nx), con * 3, leak.clamp_min(1e-6).log() / 4, nb / (4 * ks.sqrt()) / 2, cv.clamp_min(1e-6).log() / 3, sh_cp, sim, coh, off, spread, brd, gs, (lk / 3 - 1).expand(B, P, -1)]
        f = torch.stack(f, -1); d = torch.cat([f[:, :, 1:] - f[:, :, :-1], torch.zeros_like(f[:, :, :1])], 2)                # change to the next shell
        return torch.cat([f, 3 * d[..., :9]], -1)

    def mask_iou(s, cov):
        """cov: B,P,N coverage of each token by the true mask -> exact IoU of every prefix"""
        i = s.prefix(cov); return i / (s.ks + cov.sum(-1, keepdim=True) - i)


NF = 23


def evidence(y, v, pokes, tmin=9.0, clip=4.0, eps=0.5):
    """y: B,H,N,2 residual motion, v: B,H,N its variance (bad tokens: huge). Per token log-likelihood ratio "moves with the poked
    token" vs "static or moving in some other way", summed over the frame pairs in which the poked token moves."""
    B, H, N, _ = y.shape; P = pokes.shape[1]; ix = pokes[:, None, :].expand(B, H, P)
    yp = y.gather(2, ix[..., None].expand(-1, -1, -1, 2)); vp = v.gather(2, ix); mot = (yp ** 2).sum(-1) / vp; on = (mot > tmin).float()            # B,H,P
    d2 = ((y[:, :, None] - yp[:, :, :, None]) ** 2).sum(-1); vs = v[:, :, None] + vp[..., None]; a2 = (y ** 2).sum(-1)[:, :, None]; S2 = (yp ** 2).sum(-1).clamp_min(1.0)[..., None]
    lin = -d2 / (2 * vs) - vs.log(); v1 = v[:, :, None]
    lout = torch.logaddexp(math.log(1 - eps) - a2 / (2 * v1) - v1.log(), math.log(eps) - a2 / (2 * (v1 + S2)) - (v1 + S2).log())
    llr = ((lin - lout).clamp(-clip, clip) * on[..., None]).sum(1).clamp(-6, 6); return llr, on.sum(1) > 0                                          # B,P,N ; B,P


def connect(llr, pokes, gh, gw, it=48):
    """co-moving tokens that are not connected to the poked token say nothing about its extent (another thing with the same motion): set to 0"""
    B, P, N = llr.shape; M = (llr > 0).float().scatter(2, pokes[..., None], 1.0).reshape(B * P, 1, gh, gw); X = torch.zeros(B * P, 1, N, device=llr.device).scatter_(2, pokes.reshape(-1, 1, 1), 1.0).reshape(B * P, 1, gh, gw)
    for _ in range(it): X = F.max_pool2d(X, 3, 1, 1) * M
    X = X.reshape(B, P, N); return torch.where((llr > 0) & (X < .5), torch.zeros_like(llr), llr)


def soft(llr, e=0.018):
    """log-likelihood ratio -> membership and certainty. Beyond +-4 a token is certain: 0 or 1, so that a large certain background adds
    nothing to the union (a floor of 0.018 per token would add 18 tokens to every small thing)"""
    m = ((torch.sigmoid(llr) - e) / (1 - 2 * e)).clamp(0, 1); return m, (2 * m - 1).abs()


def prefix_iou(gr, llr):
    m, w = soft(llr); i = gr.prefix(w * m); return i / (gr.prefix(w) + (w * m).sum(-1, keepdim=True) - i).clamp_min(1e-6)


def posenc2d(h, w, d):
    q = d // 4; f = torch.exp(-math.log(10000.0) * torch.arange(q).float() / q); y = torch.arange(h).float()[:, None] * f; x = torch.arange(w).float()[:, None] * f
    return torch.cat([torch.cat([y.sin(), y.cos()], -1)[:, None].expand(h, w, 2 * q), torch.cat([x.sin(), x.cos()], -1)[None].expand(h, w, 2 * q)], -1)


def tower(d, heads, layers, drop=0.0):
    l = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True, activation='gelu'); return nn.TransformerEncoder(l, layers, enable_nested_tensor=False)


class Trunk(nn.Module):
    def __init__(s, din, d, layers, heads=4, canvas=64):
        super().__init__(); s.inp = nn.Linear(din, d); s.n0 = nn.LayerNorm(d); s.sc = din ** 0.5; s.pg = nn.Parameter(torch.tensor(0.2)); s.tr = tower(d, heads, layers) if layers else nn.Identity(); s.n1 = nn.LayerNorm(d); s.cv = canvas
        s.register_buffer('pe', posenc2d(canvas, canvas, d), persistent=False)

    def forward(s, u, gh, gw):
        oy, ox = ((int(torch.randint(0, s.cv - gh + 1, (1,))), int(torch.randint(0, s.cv - gw + 1, (1,)))) if s.training else ((s.cv - gh) // 2, (s.cv - gw) // 2))
        return s.n1(s.tr(s.n0(s.inp(u * s.sc)) + s.pg * s.pe[oy:oy + gh, ox:ox + gw].reshape(gh * gw, -1)))


class GrowHalt(nn.Module):
    """content=False: only the growth curves are read (class-agnostic by construction).
    jepa=J: the state after shell k also predicts the teacher latents of shells k+1..k+J (all k in parallel); the prediction
    error of the next shells ("surprise") is handed to the halting head."""

    def __init__(s, din=384, d=128, trunk=2, layers=3, heads=4, content=True, causal=True, jepa=0, dt=64, drop=0.1, cdrop=0.0, surprise=True, latin=True):
        super().__init__(); s.content, s.causal, s.jepa, s.cdrop, s.surprise, s.dt, s.latin = content, causal, jepa, cdrop, surprise and jepa > 0, dt, latin
        if content: s.trunk = Trunk(din, d, trunk, heads); s.pool = nn.Linear(d, d); s.pk = nn.Linear(d, d); s.null = nn.Parameter(torch.zeros(d))
        s.cur = nn.Sequential(nn.Linear(NF, d), nn.GELU(), nn.Linear(d, d)); s.kemb = nn.Linear(16, d); s.inn = nn.LayerNorm(d); s.drop = nn.Dropout(drop)
        if latin and (jepa or latin == 2): s.tin = nn.Linear(dt, d)
        s.tr = tower(d, heads, layers, drop); s.out = nn.LayerNorm(d); s.q = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if jepa: s.pred = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, dt * jepa)); s.sur = nn.Linear(jepa, d); nn.init.zeros_(s.sur.weight); nn.init.zeros_(s.sur.bias)

    def forward(s, gr, cur=None, T=None, Ty=None):
        """T: B,N,dt latents the predictor may read (shell inputs); Ty: B,N,dt latents to predict (same or another frame)"""
        B, P, N = gr.shell.shape; K = gr.K; cur = gr.curves() if cur is None else cur; lk = gr.ks.float().log()[:, None] * torch.arange(1, 9, device=cur.device) * 0.45
        x = s.cur(cur) + s.kemb(torch.cat([lk.sin(), lk.cos()], -1)); M = gr.one_hot(); n = M.sum(-1).clamp_min(1)[..., None]
        if s.content:
            h = s.trunk(gr.u, gr.gh, gr.gw); c = s.pool(torch.einsum('bpkn,bnd->bpkd', M, h) / n) + s.pk(h.gather(1, gr.pokes[:, :, None].expand(-1, -1, h.shape[-1])))[:, :, None]
            if s.training and s.cdrop > 0: keep = (torch.rand(B, P, 1, 1, device=c.device) > s.cdrop).float(); c = keep * c + (1 - keep) * s.null
            x = x + c
        if hasattr(s, 'tin'): x = x + s.tin(torch.einsum('bpkn,bnd->bpkd', M, T) / n)
        x = s.drop(s.inn(x)).reshape(B * P, K, -1); mask = torch.triu(torch.full((K, K), float('-inf'), device=x.device), 1) if s.causal else None
        z = s.out(s.tr(x, mask=mask)).reshape(B, P, K, -1); lj = torch.zeros((), device=x.device)
        if s.jepa:
            t = torch.einsum('bpkn,bnd->bpkd', M, T if Ty is None else Ty) / n; p = s.pred(z).reshape(B, P, K, s.jepa, s.dt); e = []
            for j in range(s.jepa): q = F.smooth_l1_loss(p[:, :, :K - 1 - j, j], t[:, :, 1 + j:], reduction='none').mean(-1); e.append(F.pad(q, (0, 1 + j)))
            e = torch.stack(e, -1); lj = e.sum() / (B * P * (K - 1) * s.jepa)
            if s.surprise: z = z + s.sur((e.detach() + 1e-3).log())
        s.state = z.detach(); return s.q(z)[..., 0], lj


def value_loss(logit, iou, w, lam=1.0, T=1.0):
    """dense target for every prefix + expected regret of the halting choice. w: B,P weight of the poke"""
    q = F.binary_cross_entropy_with_logits(logit, iou, reduction='none').mean(-1); ent = -(iou * iou.clamp(1e-6, 1).log() + (1 - iou) * (1 - iou).clamp(1e-6, 1).log()).mean(-1)
    pi = torch.softmax(logit / T * 4, -1); reg = iou.max(-1)[0] - (pi * iou).sum(-1); W = w.sum().clamp_min(1e-6); return ((q - ent) * w).sum() / W, (reg * w).sum() / W
