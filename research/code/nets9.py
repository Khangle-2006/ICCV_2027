"""Round 5 networks. Same parts as gh.py / nets4.py with: any backbone (and optionally several of its layers), clicks as boundary conditions of
the same linear system, a solve whose backward pass reuses the factor, and the loss in region space."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, math, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, HERE)
import gh, nets4


class Solve(torch.autograd.Function):
    """x = A^-1 E for symmetric positive definite A. The gradient needs one more solve with the same factor."""
    @staticmethod
    def forward(ctx, A, E): L = torch.linalg.cholesky(A); x = torch.cholesky_solve(E, L); ctx.save_for_backward(L, x); return x
    @staticmethod
    def backward(ctx, g): L, x = ctx.saved_tensors; lam = torch.cholesky_solve(g, L); return -lam @ x.transpose(1, 2), None


def system(W, rho): return torch.diag_embed(W.double().sum(-1) + rho.double()) - W.double()


def green(W, rho, idx):
    """columns idx (B,M) of the inverse: B,N,M"""
    B, N, _ = W.shape; E = torch.zeros(B, N, idx.shape[1], device=W.device, dtype=torch.double).scatter_(1, idx[:, None], 1.0); return Solve.apply(system(W, rho), E)


def respond(W, rho, pokes): X = green(W, rho, pokes); d = X.gather(1, pokes[:, None]); return (X / d).transpose(1, 2).float().clamp_min(1e-12)


def from_columns(X, idx, sign, valid):
    """Response to several clicks from the columns of the inverse. X: B,N,P*C ; idx, sign, valid: B,P,C. The clicked tokens are held at 1
    (positive) or 0 (negative): R = G[:, C] (G[C, C])^-1 b. A further click is a low-rank update; nothing is factorised again."""
    B, P, C = idx.shape; N = X.shape[1]; X = X.reshape(B, N, P, C).permute(0, 2, 1, 3)                          # B,P,N,C
    v = valid.double(); M = X.gather(2, idx[..., None].expand(-1, -1, -1, C)) * v[:, :, :, None] * v[:, :, None]; M = M + torch.diag_embed(1 - v); b = (sign.double() * v)[..., None]
    s = torch.diagonal(M, dim1=-2, dim2=-1).clamp_min(1e-30).sqrt(); M = M / s[..., None] / s[..., None, :] + 1e-9 * torch.eye(C, device=M.device, dtype=M.dtype); w = torch.linalg.solve(M, b / s[..., None]) / s[..., None]; return (X * v[:, :, None] @ w)[..., 0].float().clamp(0, 1).clamp_min(1e-12)


def superpose(X, idx, sign, valid, gamma=.5):
    """Several clicks by superposition: the response to the positive clicks (held at 1 together) minus gamma times the response to the negative
    clicks. Tokens are ranked by how much more they follow the pokes than the points said to be outside. gamma None: all clicks held (1 or 0)."""
    if gamma is None: return from_columns(X, idx, sign, valid)
    p, n = valid & (sign > 0), valid & (sign < .5); a = from_columns(X, idx, p.float(), p)
    if not n.any(): return a
    b = torch.where(n.any(-1, keepdim=True), from_columns(X, idx, n.float(), n), torch.zeros_like(a)); return torch.where(b > 0, torch.maximum(a - gamma * b, 1e-9 * a), a).clamp_min(1e-12)


def respond_clicks(W, rho, idx, sign, valid, gamma=.5): B, P, C = idx.shape; return superpose(green(W, rho, idx.reshape(B, P * C)), idx, sign, valid, gamma)


class Trunk(gh.Trunk):
    """reads only the first `din` of the features it is given (what follows are contours, see backbones.local)"""
    def forward(s, f, g1, g2): return super().forward(f[..., :s.inp.in_features], g1, g2)


def pairs4(g1, g2, dev): i = torch.arange(g1 * g2, device=dev).reshape(g1, g2); return torch.stack([i[:, :-1].reshape(-1), i[:, 1:].reshape(-1)]), torch.stack([i[:-1].reshape(-1), i[1:].reshape(-1)])


class Grown(gh.Growth):
    """order, shells and curves for a response with one or several clicks; f: the features given to the trunks (u: last layer only)"""
    def __init__(s, u, g1, g2, pokes, W, R, f=None, K=56, idx=None, sign=None, valid=None, sigma=2.0):
        if idx is not None:                                                                       # positive clicks first, negative ones last
            pos, neg = valid & (sign > 0), valid & (sign < .5); R = R.scatter_reduce(2, idx, torch.where(pos, 1.5, 0.).to(R), 'amax'); hit = torch.zeros_like(R).scatter_reduce(2, idx, neg.to(R), 'amax'); R = torch.where((hit > 0) & (R < 1.4), torch.full_like(R, 1e-12), R)
        super().__init__(u, g1, g2, pokes, K=K, sigma=sigma, W=W, R=R, pad=True); s.R = s.R.clamp(max=1.); s.f = u if f is None else f; s.clicks = None if idx is None else (idx, sign, valid)

    def contour(s):
        """three more curves and their change: how strong the image contours are along the border of every region (mean and weakest parts), and against those inside"""
        bar = s.f[..., -2:]; h, v = pairs4(s.gh, s.gw, bar.device); e = torch.cat([h, v], 1); w = torch.cat([bar[:, h[0], 0], bar[:, v[0], 1]], 1); one = torch.ones_like(w); nb = s.cut(e, one).clamp_min(1); m = s.cut(e, w) / nb; leak = s.cut(e, torch.exp(-2 * w)) / nb
        B, P, N = s.shell.shape; hi = torch.maximum(s.shell[:, :, e[0]], s.shell[:, :, e[1]]); z = lambda x: torch.zeros(B, P, s.K + 1, device=w.device).scatter_add_(2, hi, x[:, None].expand(B, P, -1).contiguous())[:, :, :s.K].cumsum(2); ins = z(w) / z(one).clamp_min(1)
        f = torch.stack([torch.log(m + .1), leak.clamp_min(1e-4).log() / 2, torch.log((m + .1) / (ins + .1))], -1); d = torch.cat([f[:, :, 1:] - f[:, :, :-1], torch.zeros_like(f[:, :, :1])], 2); return torch.cat([f, 2 * d], -1)


class Springs(nets4.SpringHead):
    """log W = beta (cos - 1) + a_i + a_j - |e_i - e_j|^2 ; anchors rho exp(k_i)"""
    def __init__(s, din=384, d=128, trunk=2, **kw): super().__init__(din=din, d=d, trunk=trunk, **kw); s.trunk = Trunk(din, d, trunk)

    def forward(s, u, g1, g2, f=None, h=None): return super().forward(u, g1, g2, h=s.trunk(u if f is None else f, g1, g2) if h is None else h)


class Reader(gh.GrowHalt):
    def __init__(s, clicks=False, second=False, use=(1, 1), bars=False, belief=False, peek=0, **kw):
        super().__init__(**kw); s.bars = bars; s.peek = peek;                            # peek: how many shells ahead stop k may look (-1: all)
        s.none = nn.Linear(kw['d'], 1) if belief else None; s.trunk = Trunk(kw['din'], kw['d'], kw['trunk'])
        if bars: s.cur = nn.Sequential(nn.Linear(gh.NF + 6, kw['d']), nn.GELU(), nn.Linear(kw['d'], kw['d']))
        s.use = use                                                                    # ablations: read the growth curves? read the content of the shells?
        if second: s.q2 = nn.Sequential(nn.Linear(kw['d'], kw['d']), nn.GELU(), nn.Linear(kw['d'], 1))                 # control: precision and recall of every stop instead of its value
        if clicks: s.nk = nn.Linear(kw['d'], kw['d']); nn.init.zeros_(s.nk.weight); nn.init.zeros_(s.nk.bias); s.tag = nn.Linear(3, kw['d']); nn.init.zeros_(s.tag.weight); nn.init.zeros_(s.tag.bias)

    def forward(s, gr, cur=None, T=None, h=None):
        B, P, N = gr.shell.shape; K = gr.K; cur = (gr.curves() if s.use[0] else torch.zeros(B, P, K, gh.NF, device=gr.f.device)) if cur is None else cur; cur = torch.cat([cur, gr.contour()], -1) if s.bars else cur; lk = gr.ks.float().log()[:, None] * torch.arange(1, 9, device=cur.device) * 0.45
        x = s.cur(cur if s.use[0] else cur * 0) + s.kemb(torch.cat([lk.sin(), lk.cos()], -1)); M = gr.one_hot(); n = M.sum(-1).clamp_min(1)[..., None]; h = s.trunk(gr.f, gr.gh, gr.gw) if h is None else h; h = h if s.use[1] else h * 0
        x = x + s.pool(torch.einsum('bpkn,bnd->bpkd', M, h) / n)
        if gr.clicks is None or not hasattr(s, 'nk'): x = x + s.pk(h.gather(1, gr.pokes[:, :, None].expand(-1, -1, h.shape[-1])))[:, :, None]
        else:
            i, sg, va = gr.clicks; C = i.shape[-1]; H = h.gather(1, i.reshape(B, P * C, 1).expand(-1, -1, h.shape[-1])).reshape(B, P, C, -1); p, q = (va & (sg > 0)).float(), (va & (sg < .5)).float(); mean = lambda w: (H * w[..., None]).sum(2) / w.sum(2).clamp_min(1)[..., None]
            x = x + (s.pk(mean(p)) + s.nk(mean(q)) * (q.sum(2) > 0)[..., None] + s.tag(torch.stack([(p.sum(2) - 1) / 4, q.sum(2) / 4, (q.sum(2) > 0).float()], -1)))[:, :, None]
        x = s.drop(s.inn(x)).reshape(B * P, K, -1); mask = torch.triu(torch.full((K, K), float('-inf'), device=x.device), 1 + s.peek) if s.causal and s.peek >= 0 else None
        z = s.out(s.tr(x, mask=mask)).reshape(B, P, K, -1); s.state = z.detach(); q = s.q(z)[..., 0]
        if s.none is not None:                                                                     # the output is one belief: where the thing ends, or (last entry) that no stop of this chain fits; the values follow from it
            s.logp = torch.log_softmax(torch.cat([q.masked_fill(~live_stops(gr.ks), -1e4), s.none(z[:, :, -1])], -1), -1); q = torch.matmul(s.logp[..., :-1].exp(), lam(gr.ks)).clamp(1e-5, 1 - 1e-5).logit()
        if hasattr(s, 'q2'): s.two = (q, s.q2(z)[..., 0]); p, r = (torch.sigmoid(v).clamp(1e-4, 1) for v in s.two); q = torch.logit((1 / (1 / p + 1 / r - 1)).clamp(1e-4, 1 - 1e-4))
        return q, torch.zeros((), device=x.device)


def lam(ks): k = ks.float(); return torch.minimum(k[..., :, None], k[..., None, :]) / torch.maximum(k[..., :, None], k[..., None, :])      # IoU between any two stops of a chain


@torch.no_grad()
def unmix(q, ks, it=200):
    """curves q (.., K) along a chain with sizes ks (K) -> p >= 0 over the distinct stops with q = p Lam (multiplicative updates)"""
    L = lam(ks); n = L.sum(0); p = torch.full_like(q, 1 / q.shape[-1]) * live_stops(ks)
    for _ in range(it): p = p * torch.matmul(q / torch.matmul(p, L).clamp_min(1e-6), L) / n
    return p / p.sum(-1, keepdim=True).clamp_min(1)


def region_loss(q, iou, ks, live):
    """Squared distance, in the space where the inner product of two regions is their IoU, between the predicted mean embedding and the true
    region, as far as one growth chain can see it: e' K^-1 e with K_kl = min/max of the sizes. K is a Markov kernel, so this is a sum over
    neighbours: values and slopes both have to match. q: logits ..,K ; iou ..,K ; ks: K (or L,K) sizes ; live: which stops exist"""
    e = torch.sigmoid(q) - iou; r = ks[..., :-1].float() / ks[..., 1:].float(); ok = live[..., 1:].float(); v = (1 - r ** 2).clamp_min(1e-3); return e[..., 0] ** 2 + ((e[..., 1:] - r * e[..., :-1]) ** 2 / v * ok).sum(-1)


def live_stops(ks): return torch.cat([torch.ones_like(ks[..., :1], dtype=torch.bool), ks[..., 1:] > ks[..., :-1]], -1)
