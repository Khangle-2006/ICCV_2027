"""LIGH: Look - Infer - Grow - Halt.

One or a few clicks on one image -> the region that would move with the clicked point. Learned only from watching video (no masks).

One idea behind every part: the candidate answers to a poke lie inside one another, so the only thing that is uncertain is
WHERE A GROWING REGION SHOULD STOP, and one number per possible stop, its expected IoU, is enough to decide.

    GROW     tokens joined by springs; pulling the clicked token moves the others. Sorting the response gives nested regions
             S_1 c S_2 c ... c S_K. A further click is one more right-hand side of the same linear system. Pixels are smaller tokens:
             the border of the chosen region is sharpened by the same energy one level down
    READ     a causal transformer walks along the regions of one look and predicts the expected IoU of stopping at each; a second
             one lets the stops of all looks (zooms) see each other. These values are a blurred belief about where the thing ends, and
             the belief can be read off them exactly
    DECIDE   where to stop, whether another look would hold the thing better (inferred from the belief, before it is taken), which other
             answers to offer, what to ask: whatever leaves the highest expected IoU

    net = LIGH.load('weights/ligh_s0.pt')
    scene = net.look(image, (x, y))            # image: H x W x 3 uint8 RGB; click in fractions of the frame
    scene.answer().mask                        # H x W bool
    scene.alternatives(3)                      # three different answers: the best one, then what adds most to it
    scene.click((x2, y2), inside=False)        # a correction; the looks taken are not computed again, but one more may be taken
    question = scene.ask()                     # "does the point question.xy belong to it?", the most useful yes/no question (None: nothing worth asking)
    scene.reply(question, yes=True)            # no network is run
    scene.answer()
    masks[scene.choose(masks)]                 # of the masks that another system gives for this click, the one expected to move with it

This file holds no training code; training and evaluation are in research/."""
import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.backends.cuda.preferred_linalg_library('cusolver')     # the MAGMA path of torch 2.2 can crash on batched solves

ZOOMS = (1.0, 1.5, 2.0, 3.0)      # tokens per base token; the base grid has 32 tokens on the long side of the image
SHELLS = 56                       # nested regions per look, log-spaced in size
CURVES = 23                       # growth-curve features per region
MINUS = 0.5                       # weight of the response to "outside" clicks
DOUBT = 0.1                       # weight left to the stops that a reply about one point speaks against
CAUTION = 0.3                     # the same when the value is shown: with .1 the shown values rise about twice as fast as the true IoU
PIXEL = dict(beta=2000.0, anchor=0.01, band=14, slope=4.0, iters=30, disc=4, reach=2)


# ------------------------------------------------------------------ LOOK

@dataclass
class Window:
    """a crop of th x tw tokens at (y, x) of the frame resized to H x W"""
    y: int
    x: int
    H: int
    W: int
    th: int
    tw: int


def base_grid(h, w, long_side=32):
    s = long_side / max(h, w)
    return max(1, int(round(h * s))), max(1, int(round(w * s)))


def place_window(shape, click, zoom, ps, budget=32):
    gh, gw = base_grid(*shape[:2])
    th, tw = min(budget, int(round(gh * zoom))), min(budget, int(round(gw * zoom)))
    H, W = max(th * ps, int(round(gh * zoom * ps))), max(tw * ps, int(round(gw * zoom * ps)))
    near = ps * 8 / 14
    H, W = (th * ps if abs(H - th * ps) < near else H), (tw * ps if abs(W - tw * ps) < near else W)
    y = int(np.clip(round(click[1] * H - th * ps / 2), 0, H - th * ps))
    x = int(np.clip(round(click[0] * W - tw * ps / 2), 0, W - tw * ps))
    return Window(y, x, H, W, th, tw)


def resize(image, H, W):
    if image.shape[:2] == (H, W):
        return image
    return cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA if H < image.shape[0] else cv2.INTER_CUBIC)


class FrozenTokens(nn.Module):
    """A self-supervised image backbone, never trained here -> unit-length tokens of the last layer, and what the small trunks read:
    the same tokens, next to those of some earlier blocks if `extra` names them."""
    MODELS = {'dinov2_s': ('vit_small_patch14_reg4_dinov2.lvd142m', 14, 384),
              'dinov3_s': ('vit_small_patch16_dinov3.lvd1689m', 16, 384),
              'dinov3_sp': ('vit_small_plus_patch16_dinov3.lvd1689m', 16, 384),
              'pe_s': ('vit_pe_spatial_small_patch16_512.fb', 16, 384)}

    def __init__(self, name, extra=(), weights=None):
        super().__init__()
        import timm
        model, self.ps, dim = self.MODELS[name]
        self.extra, self.width = tuple(extra), dim * (1 + len(extra))
        self.vit = timm.create_model(model, pretrained=weights is None, dynamic_img_size=True, num_classes=0)
        if weights is not None:
            import safetensors.torch as st
            missing = [k for k in self.vit.load_state_dict(st.load_file(weights), strict=False).missing_keys if 'head' not in k and 'attn_pool' not in k]
            if missing:
                raise ValueError(f'{weights} does not hold {model}: {len(missing)} tensors are missing, e.g. {missing[0]}')
        self.vit.eval().requires_grad_(False)
        cfg = self.vit.pretrained_cfg
        self.register_buffer('mean', torch.tensor(cfg['mean'])[None, :, None, None])
        self.register_buffer('std', torch.tensor(cfg['std'])[None, :, None, None])

    @torch.no_grad()
    def forward(self, crop):
        x = torch.from_numpy(crop).to(self.mean.device).permute(2, 0, 1)[None].float() / 255
        x = (x.clamp(0, 1) - self.mean) / self.std
        with torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda):
            if not self.extra:
                layers = [self.vit.forward_features(x)[:, self.vit.num_prefix_tokens:]]
            else:
                last = len(self.vit.blocks) - 1
                layers = self.vit.forward_intermediates(x, indices=[*self.extra, last], norm=True, output_fmt='NLC', intermediates_only=True)
        layers = [F.normalize(t.float(), dim=-1) for t in layers]
        return layers[-1], torch.cat([layers[-1], *layers[:-1]], -1)


# ------------------------------------------------------------------ GROW

def positions(gh, gw, device):
    yy, xx = torch.meshgrid(torch.arange(gh, device=device).float(), torch.arange(gw, device=device).float(), indexing='ij')
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], -1)


def tower(d, heads, layers, drop=0.0):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True, activation='gelu')
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class Trunk(nn.Module):
    """Small transformer on top of the frozen tokens, with a weak position code."""

    def __init__(self, din, d=128, layers=2, heads=4, canvas=64):
        super().__init__()
        self.inp, self.n0, self.n1 = nn.Linear(din, d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.pg = nn.Parameter(torch.tensor(0.2))
        self.tr, self.scale, self.canvas = tower(d, heads, layers), din ** 0.5, canvas
        q = d // 4
        f = torch.exp(-math.log(10000.0) * torch.arange(q).float() / q)
        t = torch.arange(canvas).float()[:, None] * f
        t = torch.cat([t.sin(), t.cos()], -1)
        self.register_buffer('pe', torch.cat([t[:, None].expand(canvas, canvas, 2 * q), t[None].expand(canvas, canvas, 2 * q)], -1), persistent=False)

    def forward(self, f, gh, gw):
        oy, ox = (self.canvas - gh) // 2, (self.canvas - gw) // 2
        return self.n1(self.tr(self.n0(self.inp(f * self.scale)) + self.pg * self.pe[oy:oy + gh, ox:ox + gw].reshape(gh * gw, -1)))


class Springs(nn.Module):
    """log W_ij = beta (cos(u_i, u_j) - 1) - |x_i - x_j|^2 / (2 sigma^2)     frozen affinity
                  + a_i + a_j - |e_i - e_j|^2                               learned from motion (close to zero at the start)
    and one anchor per token, rho_i = rho exp(c_i)."""

    def __init__(self, din, d=128, k=32, beta=25.0, sigma=2.0, rho=0.01, scale=0.3, trunk=True):
        super().__init__()
        self.trunk = Trunk(din, d) if trunk else None
        self.e = nn.Linear(d, k + 2)
        self.beta, self.sigma, self.rho, self.scale = beta, sigma, rho, scale

    def forward(self, u, h, gh, gw):
        pos = positions(gh, gw, u.device)
        near = torch.exp(-torch.cdist(pos, pos) ** 2 / (2 * self.sigma ** 2)).fill_diagonal_(0)
        near = torch.where(near < 1e-6, torch.zeros_like(near), near)
        o = self.scale * self.e(h)[0]
        e, a, c = o[:, :-2], o[:, -2], o[:, -1]
        sq = (e ** 2).sum(-1)
        dist = (sq[:, None] + sq[None] - 2 * e @ e.T).clamp_min(0)
        log_w = self.beta * (u[0] @ u[0].T - 1) + a[:, None] + a[None] - dist
        return torch.exp(log_w.clamp(max=6.0)) * near, self.rho * torch.exp(c.clamp(-5, 5))


class Elastic:
    """A = diag(W 1 + rho) - W is factorised once; every click is one column of its inverse."""

    def __init__(self, W, rho):
        W, rho = W.double(), rho.double()
        self.L = torch.linalg.cholesky(torch.diag(W.sum(-1) + rho) - W)
        self.columns, self.tokens, self.signs = [], [], []

    def click(self, token, inside):
        if token in self.tokens:
            return
        e = torch.zeros(len(self.L), 1, device=self.L.device, dtype=torch.double)
        e[token] = 1
        self.columns.append(torch.cholesky_solve(e, self.L)[:, 0])
        self.tokens.append(token)
        self.signs.append(bool(inside))

    def _held(self, which):
        """displacement of every token when these clicked tokens are moved by 1 together: G[:, C] G[C, C]^-1 1"""
        X = torch.stack([self.columns[i] for i in which], -1)
        M = X[[self.tokens[i] for i in which]]
        s = M.diagonal().clamp_min(1e-30).sqrt()
        M = M / s[:, None] / s[None] + 1e-9 * torch.eye(len(s), device=M.device, dtype=M.dtype)
        w = torch.linalg.solve(M, (1 / s)[:, None]) / s[:, None]
        return (X @ w)[:, 0].float().clamp(0, 1).clamp_min(1e-12)

    def response(self):
        """superposition: follows the inside clicks minus half of follows the outside clicks"""
        if len(self.tokens) == 1:
            x = self.columns[0]
            return (x / x[self.tokens[0]]).float().clamp_min(1e-12)
        inside = [i for i, s in enumerate(self.signs) if s]
        outside = [i for i, s in enumerate(self.signs) if not s]
        R = self._held(inside)
        if outside:
            R = torch.maximum(R - MINUS * self._held(outside), 1e-9 * R).clamp_min(1e-12)
        return R


class Growth:
    """The tokens of one look in the order in which they answer, cut into K shells of log-spaced size."""

    def __init__(self, u, gh, gw, elastic, W, K=SHELLS):
        N, dev, t = gh * gw, u.device, elastic.tokens
        self.u, self.gh, self.gw, self.N, self.W, self.K, self.poke = u[0], gh, gw, N, W, K, t[0]
        self.inside, self.outside = [i for i, s in zip(t, elastic.signs) if s], [i for i, s in zip(t, elastic.signs) if not s]
        R = elastic.response()
        if len(t) > 1:                                                          # inside clicks first, outside clicks last
            R[self.outside] = 1e-12
            R[self.inside] = 1.5
        first = R.clone()
        first[self.poke] = 2.0
        self.order = torch.argsort(first, descending=True, stable=True)
        self.R = R.clamp(max=1.0) if len(t) > 1 else R
        self.ks = self.sizes(N, dev, K)                                         # size of every nested region
        rank = torch.empty_like(self.order)
        rank[self.order] = torch.arange(N, device=dev)
        self.shell = torch.searchsorted(self.ks, rank.contiguous() + 1)         # 0 .. K-1, K = never reached

    @staticmethod
    def sizes(N, device, K=SHELLS):
        ks = torch.unique(torch.round(torch.logspace(0, math.log10(0.9 * N), K, device=device, dtype=torch.double)).long())
        return torch.cat([ks, ks[-1:].expand(K - len(ks))])

    def one_hot(self):
        M = torch.zeros(self.K + 1, self.N, device=self.u.device)
        return M.scatter_(0, self.shell[None], 1.0)[:self.K]

    def _edges(self, lo, hi):
        pos = positions(self.gh, self.gw, self.u.device)
        D2 = torch.cdist(pos, pos) ** 2
        a, b = torch.where((D2 > lo) & (D2 < hi))
        return a[a < b], b[a < b]

    def _boundary(self, edges, w):
        """sum of edge weights across the border of every nested region"""
        a, b = self.shell[edges[0]], self.shell[edges[1]]
        z = torch.zeros(self.K + 1, device=w.device)
        z.scatter_add_(0, torch.minimum(a, b), w)
        z.scatter_add_(0, torch.maximum(a, b), -w)
        return z[:self.K].cumsum(0)

    def curves(self):
        """How the response, the border and the content change while the region grows: K x 23 numbers."""
        u, pos, M, ks = self.u, positions(self.gh, self.gw, self.u.device), self.one_hot(), self.ks.float()
        n = M.sum(-1).clamp_min(1)
        e8, e3 = self._edges(0.5, 2.5), self._edges(0.5, 9.5)
        lr = self.R.clamp_min(1e-12).log()[self.order[self.ks - 1]]
        c8 = (u[e8[0]] * u[e8[1]]).sum(-1)
        nb = self._boundary(e8, torch.ones_like(c8))
        contrast = self._boundary(e8, 1 - c8) / nb.clamp_min(1)
        leak = self._boundary(e8, torch.exp(10 * (c8 - 1))) / nb.clamp_min(1)
        volume = M @ self.W.sum(-1)
        conduct = self._boundary(e3, self.W[e3[0], e3[1]]) / volume.cumsum(0).clamp_min(1e-6)
        like_poke = (M @ (u @ u[self.poke])) / n
        su = M @ u
        pu = su.cumsum(0)
        coherence = pu.norm(dim=-1).clamp_min(1e-6) / ks
        before = torch.cat([pu[:1], pu[:-1]])
        like_region = (su / n[:, None] * F.normalize(before, dim=-1)).sum(-1)
        centre = (M @ pos).cumsum(0) / ks[:, None]
        second = (M @ (pos ** 2).sum(-1)).cumsum(0) / ks
        offset = (centre - pos[self.poke]).norm(dim=-1) / ks.sqrt()
        spread = (second - (centre ** 2).sum(-1)).clamp_min(0).sqrt() / ks.sqrt()
        rim = ((pos[:, 0] < .5) | (pos[:, 0] > self.gw - 1.5) | (pos[:, 1] < .5) | (pos[:, 1] > self.gh - 1.5)).float()
        at_rim = (M @ rim).cumsum(0) / ks.sqrt()
        like_rest = (F.normalize(pu, dim=-1) * F.normalize(self.N * u.mean(0)[None] - pu, dim=-1)).sum(-1)
        f = torch.stack([lr / 6, lr - torch.cat([lr[1:], lr[-1:]]), contrast * 3, leak.clamp_min(1e-6).log() / 4, nb / (4 * ks.sqrt()) / 2,
                         conduct.clamp_min(1e-6).log() / 3, like_poke, like_region, coherence, offset, spread, at_rim, like_rest, ks.log() / 3 - 1], -1)
        step = torch.cat([f[1:] - f[:-1], torch.zeros_like(f[:1])])
        return torch.cat([f, 3 * step[:, :9]], -1)

    def window_flags(self, w, ps):
        """does the region touch each border of the window, and is the frame cut there? (the thing may go on outside)"""
        dev = self.u.device
        yy, xx = torch.arange(self.N, device=dev) // self.gw, torch.arange(self.N, device=dev) % self.gw
        border = torch.stack([yy == 0, yy == self.gh - 1, xx == 0, xx == self.gw - 1]).float()
        touch = ((self.one_hot() @ border.T).cumsum(0) > 0).float()
        cut = torch.tensor([w.y > 2, w.y < w.H - w.th * ps - 2, w.x > 2, w.x < w.W - w.tw * ps - 2], device=dev).float()
        cut_here = touch * cut[None]
        return torch.cat([touch, cut_here, cut_here.amax(-1, keepdim=True)], -1)


# ------------------------------------------------------------------ the same growth, one level down: pixels

def _shift(x, dy, dx):
    """position i holds the value of its neighbour i + (dy, dx); zero outside"""
    H, W = x.shape[-2:]
    y = torch.zeros_like(x)
    y[..., max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)] = x[..., max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
    return y


def lab(x):
    """3,H,W in 0..1 -> CIE Lab / 100"""
    x = torch.where(x > .04045, ((x + .055) / 1.055).clamp_min(0) ** 2.4, x / 12.92)
    M = torch.tensor([[.412453, .357580, .180423], [.212671, .715160, .072169], [.019334, .119193, .950227]], device=x.device)
    z = torch.einsum('ij,jhw->ihw', M, x) / torch.tensor([.950456, 1., 1.088754], device=x.device)[:, None, None]
    f = torch.where(z > .008856, z.clamp_min(1e-8) ** (1 / 3), 7.787 * z + 16 / 116)
    return torch.stack([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])]) / 100


def grow_pixels(img, prior, pin, near, beta, anchor, band, iters):
    """Neighbouring pixels are joined by springs that are stiff where the colour does not change; every pixel of a band around the border
    is anchored to what its token said (prior); the rest is held. Conjugate gradients -> potential in 0..1.  pin: -1 free, 0/1 clicked"""
    m, k = (prior > .5).float()[None, None], 2 * band + 1
    def widest(x): return F.max_pool2d(F.max_pool2d(x, (k, 1), 1, (band, 0)), (1, k), 1, (0, band))[0, 0]
    grown, core = widest(m) > 0, -widest(-m) > 0
    free = ((grown & ~core) | near) & (pin < 0)
    held = torch.where(pin >= 0, (pin == 1).float(), torch.where(free, torch.zeros_like(prior), core.float()))
    steps, inside, springs = ((0, 1), (1, 0), (1, 1), (1, -1)), torch.ones_like(prior), []
    for dy, dx in steps:
        d2 = ((_shift(img, dy, dx) - img) ** 2).sum(0)
        springs.append(torch.exp(-beta * d2) / math.hypot(dy, dx) * (_shift(inside, dy, dx) > 0))

    def pull(x):
        s = 0
        for w, (dy, dx) in zip(springs, steps):
            s = s + w * _shift(x, dy, dx) + _shift(w * x, -dy, -dx)
        return s

    u, deg = free.float(), pull(inside) + anchor
    A = lambda v: u * (deg * v - pull(v))
    x = u * prior
    r = u * (anchor * prior + pull(held)) - A(x)
    z = r / deg
    p, rz = z, (r * z).sum()
    for _ in range(iters):
        Ap = A(p)
        a = rz / (p * Ap).sum().clamp_min(1e-12)
        x, r = x + a * p, r - a * Ap
        z = r / deg
        rn = (r * z).sum()
        p, rz = z + rn / rz.clamp_min(1e-12) * p, rn
    return torch.where(free, x, held)


# ------------------------------------------------------------------ READ

class Reader(nn.Module):
    """Causal transformer over the shells of one look: state k -> value of region S_k."""

    def __init__(self, din, d=128, layers=3, heads=4):
        super().__init__()
        self.trunk = Trunk(din, d, heads=heads)
        self.pool, self.pk, self.nk = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)      # content of the shell; inside clicks; outside clicks
        self.tag = nn.Linear(3, d)
        self.cur = nn.Sequential(nn.Linear(CURVES, d), nn.GELU(), nn.Linear(d, d))
        self.kemb, self.inn, self.out = nn.Linear(16, d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.tr = tower(d, heads, layers)
        self.q = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, g, h, several=False):
        lk = g.ks.float().log()[:, None] * torch.arange(1, 9, device=g.u.device) * 0.45
        M, h = g.one_hot(), h[0]
        x = self.cur(g.curves()) + self.kemb(torch.cat([lk.sin(), lk.cos()], -1)) + self.pool(M @ h / M.sum(-1).clamp_min(1)[:, None])
        x = x + self.pk(h[g.inside].mean(0))
        if several:                                                              # more than one click was made, also if this look holds only one
            if g.outside:
                x = x + self.nk(h[g.outside].mean(0))
            x = x + self.tag(torch.tensor([(len(g.inside) - 1) / 4, len(g.outside) / 4, float(bool(g.outside))], device=x.device))
        causal = torch.triu(torch.full((g.K, g.K), float('-inf'), device=x.device), 1)
        z = self.out(self.tr(self.inn(x)[None], mask=causal))[0]
        return z, self.q(z)[..., 0]


class Across(nn.Module):
    """One token per (look, stop): the stops of all looks taken see each other."""

    def __init__(self, d=128, layers=3, heads=4, din=128):
        super().__init__()
        self.st, self.win = nn.Linear(din, d), nn.Linear(9, d)
        self.own = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.geo = nn.Sequential(nn.Linear(11, d), nn.GELU(), nn.Linear(d, d))
        self.n, self.no, self.tr = nn.LayerNorm(d), nn.LayerNorm(d), tower(d, heads, layers)
        self.q = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, z, q, win, ks, zoom):
        """reader states z: L,K,d ; its values q: L,K ; win: L,K,9 ; sizes ks: L,K ; zoom: L -> value (logit of the expected IoU): L,K"""
        L, K, d = z.shape
        lk, lz = ks.float().log(), zoom.log2()[:, None].expand(L, K)
        area = lk - 2 * math.log(2) * lz                                        # log size of the region in base tokens
        w = area[..., None] * torch.arange(1, 5, device=z.device) * .45
        place = self.geo(torch.cat([w.sin(), w.cos(), (area / 3 - 1)[..., None], (lk / 3 - 1)[..., None], lz[..., None]], -1))
        own = self.own(torch.stack([q / 2, torch.sigmoid(q), (q - q.amax(-1, keepdim=True)) / 2], -1))
        h = self.n(self.st(z) + self.win(win) + own + place).reshape(1, L * K, d)
        return self.q(self.no(self.tr(h)).reshape(L, K, d))[..., 0] + q


# ------------------------------------------------------------------ DECIDE

@dataclass
class Answer:
    mask: np.ndarray           # H x W bool, at the size of the input image
    value: float               # predicted IoU of the region
    look: int                  # index of the zoom it was read at
    stop: int                  # index of the nested region


@dataclass
class Question:
    xy: tuple                  # does this point belong to the thing? (fractions of the frame)
    yes: float                 # predicted chance of a yes
    gain: float                # what the reply is expected to add to the IoU of the best answer (on the development sets about half of it is found)


def overlaps(area):
    """IoU of any two nested regions, from their sizes: n -> n x n"""
    return torch.minimum(area[:, None], area[None]) / torch.maximum(area[:, None], area[None])


def belief(q, ks):
    """Values of nested regions are a blurred belief about where the thing ends: q = p Lam with p >= 0 holds exactly if s q(s), as a function of
    s^2, is concave and never falls, and p sits at its bends. Predicted values need not be of this form. They are replaced by the least curve of
    this form that is nowhere below them, a concave hull: it has the same maximum at the same stop. sum(p) < 1 is what no stop expresses.
    q, ks: L x K, one chain per row -> p: L x K"""
    S, Q = ks.double().cpu().numpy(), q.double().cpu().numpy()
    P = np.zeros_like(Q)
    for s, v, p in zip(S, Q, P):
        live = np.flatnonzero(np.diff(s, prepend=0) > 0)                         # equal sizes are the same stop
        x, f = np.r_[0, s[live] ** 2], np.r_[0, np.maximum.accumulate(s[live] * v[live])]
        h = [0]                                                                  # corners of the hull
        for k in range(1, len(x)):
            while len(h) > 1 and (f[h[-1]] - f[h[-2]]) * (x[k] - x[h[-1]]) <= (f[k] - f[h[-1]]) * (x[h[-1]] - x[h[-2]]):
                h.pop()
            h.append(k)
        slope = np.append(np.diff(f[h]) / np.diff(x[h]), 0)
        p[live[np.array(h[1:]) - 1]] = np.sqrt(x[h[1:]]) * (slope[:-1] - slope[1:])
    return torch.from_numpy(P).to(q)


def holds(curve, tokens, top=1200.0):
    """how well a chain can hold a thing that covers so many tokens: mean IoU of the best stop, measured on the training pokes in bins of log size"""
    x = (tokens.clamp(1, top - 1).log() / math.log(top) * len(curve) - .5).clamp(0, len(curve) - 1)
    i = x.floor().long().clamp(max=len(curve) - 2)
    return curve[i] * (1 - (x - i)) + curve[i + 1] * (x - i)


def on_tokens(B, w, ps):
    """masks B: n x h x w over the whole image -> the share of every token of the window that each mask covers (n x tokens), and the area of the whole mask in tokens of this look"""
    n, h, wd = B.shape
    total = F.pad(B.cumsum(1).cumsum(2), (1, 0, 1, 0))
    edges = ((torch.arange(w.th + 1, dtype=torch.double) * ps + w.y) / w.H * h).clamp(0, h), ((torch.arange(w.tw + 1, dtype=torch.double) * ps + w.x) / w.W * wd).clamp(0, wd)
    for dim, e in zip((1, 2), edges):                                            # the integral of the mask up to every edge of a token
        i = e.floor().long().clamp(max=total.shape[dim] - 2)
        f = (e - i).reshape(-1, 1) if dim == 1 else e - i
        total = total.index_select(dim, i) * (1 - f) + total.index_select(dim, i + 1) * f
    inside = total[:, 1:, 1:] - total[:, :-1, 1:] - total[:, 1:, :-1] + total[:, :-1, :-1]
    unit = (h / w.H * ps) * (wd / w.W * ps)
    return (inside / unit).clamp(0, 1).reshape(n, -1), B.sum((1, 2)) / unit


def in_frame(xy):
    """a point in fractions of the frame; x = 1 and y = 1 belong to the last token"""
    x, y = float(xy[0]), float(xy[1])
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError(f'a point is given in fractions of the frame, got ({x}, {y})')
    return min(x, 1 - 1e-6), min(y, 1 - 1e-6)


class Scene:
    """One image with the clicks and the replies made so far."""

    def __init__(self, net, image, looks):
        self.net, self.image, self.max_looks, self.clicks, self.replies, self.held, self.dev = net, image, looks, [], [], [], net.device
        self.windows = self.looks = self._values = None
        h, wd = image.shape[:2]
        f = net.detail / max(h, wd) if net.detail else 1                         # the network sees no more detail than the training frames had
        self.plain = image if f >= 1 else cv2.resize(image, (max(1, round(wd * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)

    # ---- growth and values
    @torch.no_grad()
    def click(self, xy, inside=True):
        """xy: fractions of the frame, ((column + .5) / W, (row + .5) / H). The first click must be inside; it also places the windows."""
        x, y = in_frame(xy)
        if self.looks is None and not inside:
            raise ValueError('the first click must be inside')
        self.clicks.append((x, y, bool(inside)))
        self.held.append(self.clicks[-1])                                        # clicks and replies in the order in which they were made
        if self.looks is None:
            ps = self.net.tokens.ps
            self.windows = [place_window(self.image.shape, xy, z, ps) for z in ZOOMS]
            gh, gw = base_grid(*self.image.shape[:2])
            self.zoom = torch.tensor([math.sqrt(w.H / ps * w.W / ps / (gh * gw)) for w in self.windows], device=self.dev)
            self.ks = torch.stack([Growth.sizes(w.th * w.tw, self.dev) for w in self.windows])
            self.area = (self.ks.double() / self.zoom[:, None].double() ** 2).reshape(-1)             # every (look, stop) on one scale: tokens of the base grid
            self.lam = overlaps(self.area).float()
            self.looks, self.usable = [None] * len(ZOOMS), [True] * len(ZOOMS)
            self._take(int(np.argmin([abs(z - 1) for z in ZOOMS])))
        else:
            for i, l in enumerate(self.looks):
                if l is not None:
                    self._add(i, self.clicks[-1])
        self._look_again()
        return self

    def _look_again(self):
        """Things of two tokens are too small for a chain, things that fill the window too large (net.legible). Under the belief held now, look z would
        hold the thing with IoU V(z) = sum_s p_s holds(tokens of region s in look z). As long as a look that was not taken promises more than the look
        that is trusted now, the one with the largest V is taken. Nothing is run to find out, and there is no threshold."""
        while sum(l is not None for l in self.looks) < self.max_looks:
            v, p = self._read(replies=False)
            there = torch.stack([holds(self.net.legible, self.area.float() * z ** 2) for z in self.zoom])
            V = there @ p / p.sum().clamp_min(1e-9)
            free = torch.tensor([l is None and ok for l, ok in zip(self.looks, self.usable)], device=self.dev)
            best = int(V.masked_fill(~free, -1).argmax())
            if not free[best] or not V[best] > V[int(v.argmax()) // SHELLS]:
                return
            self._take(best)

    def _take(self, i):
        w, ps, net = self.windows[i], self.net.tokens.ps, self.net
        cut = lambda image: resize(image, w.H, w.W)[w.y:w.y + w.th * ps, w.x:w.x + w.tw * ps]
        crop = cut(self.image)                                                   # the pixel step sees the full image
        u, f = net.tokens(crop if self.plain is self.image else cut(self.plain))
        h = net.reader.trunk(f, w.th, w.tw)
        W, rho = net.springs(u, h if net.springs.trunk is None else net.springs.trunk(f, w.th, w.tw), w.th, w.tw)
        self.looks[i] = dict(crop=crop, u=u, h=h, W=W, elastic=Elastic(W, rho))
        for c in self.clicks:
            self._add(i, c)

    def _add(self, i, c):
        """one more click in look i: one more column of the inverse"""
        x, y, inside = c
        w, ps, l = self.windows[i], self.net.tokens.ps, self.looks[i]
        r, q = (y * w.H - w.y) / ps, (x * w.W - w.x) / ps
        if l['elastic'].tokens and not (0 <= r < w.th and 0 <= q < w.tw):
            self.usable[i] = self.usable[i] and not inside                       # a look that misses an inside click cannot hold the answer
        else:
            l['elastic'].click(int(np.clip(r, 0, w.th - 1)) * w.tw + int(np.clip(q, 0, w.tw - 1)), inside)
        l['growth'] = Growth(l['u'], w.th, w.tw, l['elastic'], l['W'])
        l['z'], l['q'] = self.net.reader(l['growth'], l['h'], len(self.clicks) > 1)
        l['win'] = l['growth'].window_flags(w, ps)
        self._values = None                                                      # the looks have to be compared again

    @torch.no_grad()
    def values(self):
        """logit of the expected IoU of every stop of every look, L x K; -1e4: the look was not taken, or the region cannot hold all inside clicks.
        Computed once for a set of looks and clicks: replies and questions run no network"""
        if self._values is not None:
            return self._values
        v = torch.full((len(ZOOMS), SHELLS), -1e4, device=self.dev)
        i = [i for i, l in enumerate(self.looks) if l is not None and self.usable[i]]
        if i:
            v[i] = self.net.across(*(torch.stack([self.looks[j][k] for j in i]) for k in ('z', 'q', 'win')), self.ks[i], self.zoom[i])
            for j in i:
                v[j][self.ks[j] < len(self.looks[j]['growth'].inside)] = -1e4
        self._values = v
        return v

    # ---- the belief
    def _read(self, replies=True, doubt=DOUBT):
        """-> values (as above) and the belief p over all (look, stop), L K numbers: every look read on its own by belief(), all looks with the same weight.
        A reply about a point leaves the stops that contradict it only the weight doubt, because real regions are only roughly members of the chain. All
        looks speak about one unknown region, so no look is renormalised on its own: after a reply a value is the expected IoU times the chance of the replies."""
        v = self.values()
        p = belief(torch.where(v > -1e3, torch.sigmoid(v), torch.zeros_like(v)), self.ks)
        self.chance = torch.ones(len(p), device=self.dev)
        if not (replies and self.replies):
            return v, p.reshape(-1)
        total, k = p.sum(1), torch.arange(SHELLS, device=self.dev)[None]
        for xy, yes in self.replies:
            first = self._first_stop(torch.tensor([xy], dtype=torch.float64))[:, 0].to(self.dev)
            p = p * torch.where((k >= first[:, None]) == yes, 1 - doubt, doubt)
            p = p / p.sum(1).max().clamp_min(1e-30)                              # one factor for all looks: only ratios matter
        self.chance = p.sum(1) / total.clamp_min(1e-9)
        q = torch.stack([a @ overlaps(n.float()) for a, n in zip(p, self.ks)])
        return torch.where(v > -1e3, q.clamp(1e-6, 1 - 1e-6).logit(), v), p.reshape(-1)

    def _first_stop(self, xy):
        """stop at which the region of every look first holds the points xy (n x 2); beyond the last stop if it never does or if the look does not show the point: L x n"""
        out, ps = torch.full((len(ZOOMS), len(xy)), 10 * SHELLS), self.net.tokens.ps
        for i, (w, l) in enumerate(zip(self.windows, self.looks)):
            if l is not None:
                r, q = ((xy[:, 1] * w.H - w.y) / ps).floor().long(), ((xy[:, 0] * w.W - w.x) / ps).floor().long()
                ok = (r >= 0) & (r < w.th) & (q >= 0) & (q < w.tw)
                out[i, ok] = l['growth'].shell.cpu()[r[ok] * w.tw + q[ok]].long()
        return out

    # ---- decisions
    @torch.no_grad()
    def answer(self, pixels=True):
        """the stop with the highest expected IoU among all looks"""
        v, _ = self._read()
        return self._region(int(v.argmax()), pixels)

    @torch.no_grad()
    def alternatives(self, m=3, pixels=True):
        """m different answers: the best one first, then each time the size that adds most to the expected IoU of the best answer given so far; of the looks
        that have a region of about that size, the one that gives it the highest value shows it. The regions differ; after the pixel step two masks can look alike"""
        v, p = self._read()
        flat, k, out = v.reshape(-1), int(v.argmax()), []
        dead = (flat < -1e3) | (torch.diff(self.ks, dim=1, prepend=self.ks.new_zeros(len(self.ks), 1)) <= 0).reshape(-1)
        have, log = torch.zeros_like(p), self.area.log()
        for _ in range(m):
            out.append(self._region(k, pixels))
            dead[k], have = True, torch.maximum(have, self.lam[k])
            if bool(dead.all()):
                break
            k = int((torch.maximum(self.lam, have) @ p).masked_fill(dead, -1).argmax())
            k = int(flat.masked_fill(dead | ((log - log[k]).abs() >= .12), -1e5).argmax())
        return out

    @torch.no_grad()
    def ask(self):
        """The most useful question of the form "does this point belong to it?": the one whose reply leaves the highest expected IoU. Every ring of the look
        that is trusted now offers its innermost token; the reply splits the belief of every look at the stop where the region first holds that point. Of
        rings that are equally good the middle one is asked, where the reply depends least on where exactly the region ends. None: no reply is expected to
        add anything."""
        v, p = self._read()
        i, ps, total = int(v.argmax()) // SHELLS, self.net.tokens.ps, p.sum().clamp_min(1e-9)
        w, l, size = self.windows[i], self.looks[i], self.ks[i].double().cpu()
        up = p.reshape(-1, SHELLS)[i].double().flip(0).cumsum(0).flip(0).cpu()
        up = up / up[0].clamp_min(1e-12)
        ring = (torch.diff(size, prepend=size.new_zeros(1)) > 0) & (up > 1e-4) & (up < 1 - 1e-4)        # rings that split the belief of this look
        for xy, _ in self.replies:                                                                      # the same ring again would be no new evidence
            ring[int(self._first_stop(torch.tensor([xy], dtype=torch.float64))[i, 0]):][:1] = False
        ring = torch.nonzero(ring)[:, 0]
        shell = (l['growth'].shell.cpu()[None] == ring[:, None]).float()
        ring, shell = ring[shell.any(1)], shell[shell.any(1)]
        if not len(ring):
            return None
        inner = F.avg_pool2d(F.pad(shell.reshape(1, -1, w.th, w.tw), (1, 1, 1, 1)), 3, 1)[0].flatten(1) * shell     # share of the neighbours in the same ring
        token = inner.argmax(1)
        xy = torch.stack([((token % w.tw).double() + .5) * ps + w.x, ((token // w.tw).double() + .5) * ps + w.y], 1) / torch.tensor([w.W, w.H], dtype=torch.float64)
        first = self._first_stop(xy).to(self.dev)                                                       # L x rings
        yes = (torch.arange(SHELLS, device=self.dev)[None, None] >= first.T[..., None]).reshape(len(ring), -1).float()
        Y, N = (p * yes) @ self.lam, (p * (1 - yes)) @ self.lam                                         # what every region earns if the thing holds the point, and if not
        gain = (((1 - DOUBT) * Y + DOUBT * N).amax(1) + ((1 - DOUBT) * N + DOUBT * Y).amax(1) - (self.lam @ p).max()) / total
        if gain.max() < 1e-3:
            return None
        good = torch.nonzero(gain >= gain.max() - 1e-3)[:, 0].cpu()
        s = size[ring[good]]
        j = int(good[int((s * s >= s[0] * s[-1]).float().argmax())])                                    # the first whose size reaches the geometric mean of the first and the last
        return Question(tuple(xy[j].tolist()), float((1 - 2 * DOUBT) * (p * yes[j]).sum() / total + DOUBT), float(gain[j]))

    def reply(self, question, yes):
        """question: what ask() returned, or any point (x, y). Cuts the belief and, in masks of pixels, holds the point at that side of the border; no network is run.
        A second reply about the same point replaces the first."""
        if question is None:
            raise ValueError('ask() returned None: there is nothing to reply to')
        xy = in_frame(getattr(question, 'xy', question))
        self.replies = [r for r in self.replies if r[0] != xy] + [(xy, bool(yes))]
        self.held.append((*xy, bool(yes)))
        return self

    @torch.no_grad()
    def judge(self, masks):
        """What another system drew for the same click: n masks (n x h x w, 0 or 1, any size that shows the whole image) -> the IoU that each of them is expected to
        have with the region that moves, V(A) = sum_s p_s IoU(A, region s) / sum_s p_s over all stops of all looks. Nothing is trained for this, no mask is changed."""
        _, p = self._read()
        p = p.reshape(-1, SHELLS).double().cpu()
        B = torch.as_tensor(np.asarray(masks)).double()
        V, ps = torch.zeros(len(B), dtype=torch.double), self.net.tokens.ps
        for w, l, q in zip(self.windows, self.looks, p):
            if l is None or not float(q.sum()) > 0:
                continue
            share, size = on_tokens(B, w, ps)
            shell, one = l['growth'].shell.cpu(), torch.ones(w.th * w.tw, dtype=torch.double)
            both = torch.zeros(len(B), SHELLS + 1, dtype=torch.double).index_add_(1, shell, share)[:, :SHELLS].cumsum(1)
            region = torch.zeros(SHELLS + 1, dtype=torch.double).index_add_(0, shell, one)[:SHELLS].cumsum(0)
            V += (both / (region + size[:, None] - both).clamp_min(1e-6) * q).sum(1)
        return (V / p.sum().clamp_min(1e-9)).numpy()

    def choose(self, masks, confidence=None, a=1.0, g=0.0):
        """index of the mask with the highest expected IoU V. Given the other system's own confidence in each mask, the rule with three cues,
        V * confidence^a * area^g (area: share of the image), with the exponents set on our development sets: SAM ViT-B a=2.0, g=0.4;
        SAM 2.1 Hiera-L a=1.3, g=1.3; UnSAMv2 a=0.8, g=0.1 (SAM 2.1 Hiera-B+ and UnSAMv2+ did well with those of their relatives)"""
        s = np.log(np.clip(self.judge(masks), 1e-6, None))
        if confidence is not None:
            area = np.asarray(masks).reshape(len(s), -1).mean(1)
            s = s + a * np.log(np.clip(np.asarray(confidence, float), 1e-6, 1)) + g * np.log(np.clip(area, 1e-6, 1))
        return int(s.argmax())

    # ---- pixels
    def _region(self, j, pixels):
        look, stop = j // SHELLS, j % SHELLS
        v, _ = self._read(doubt=CAUTION)
        value = float(torch.sigmoid(v[look, stop])) / float(self.chance[look].clamp_min(1e-6))
        return Answer(self._mask(look, stop, pixels), min(value, 1.0), look, stop)

    def _mask(self, i, k, pixels):
        w, l, ps, dev = self.windows[i], self.looks[i], self.net.tokens.ps, self.dev
        g, H, W = l['growth'], w.th * ps, w.tw * ps
        inside = (g.shell <= k).reshape(w.th, w.tw)
        if pixels:
            lr, m = g.R.log(), int(inside.sum())
            o = lr.sort(descending=True)[0]
            cut = (o[m - 1] + o[min(m, len(o) - 1)]) / 2                         # the response half way between the last token in and the first one out
            up = F.interpolate(torch.maximum(lr, cut - 3).reshape(1, 1, w.th, w.tw), (H, W), mode='bicubic', align_corners=False)[0, 0]
            far = max(1, int(math.sqrt(m) / PIXEL['reach'] + .5))                # a small region must not spread over everything that responds like it:
            around = F.max_pool2d(inside.float()[None, None], 2 * far + 1, 1, far)[0, 0] > 0        # its mask stays within half the side of a square of its size
            up = torch.where(around.repeat_interleave(ps, 0).repeat_interleave(ps, 1), up, cut - 3)
            pin, near = np.full((H, W), -1, np.int8), np.zeros((H, W), np.uint8)
            for x, y, s in self.held:                                            # the last word about a point counts
                c = (int(x * w.W - w.x + 1e-6), int(y * w.H - w.y + 1e-6))
                cv2.circle(near, c, PIXEL['band'], 1, -1)
                cv2.circle(pin.view(np.uint8), c, PIXEL['disc'], int(s), -1)
            img = lab(torch.from_numpy(l['crop']).to(dev).permute(2, 0, 1).float() / 255)
            p = grow_pixels(img, torch.sigmoid((up - cut) * PIXEL['slope']), torch.from_numpy(pin).to(dev), torch.from_numpy(near).to(dev) > 0,
                            PIXEL['beta'], PIXEL['anchor'], int(round(PIXEL['band'] * ps / 14)), PIXEL['iters'])
        else:
            p = inside.float().repeat_interleave(ps, 0).repeat_interleave(ps, 1)
        h, wd = self.image.shape[:2]                                             # back to the pixels of the input image
        r = (torch.arange(h, device=dev) + .5) * w.H / h - w.y
        c = (torch.arange(wd, device=dev) + .5) * w.W / wd - w.x
        ok = ((r >= 0) & (r < H))[:, None] & ((c >= 0) & (c < W))[None]
        grid = torch.stack([(c.clamp(.5, W - .5) / W * 2 - 1)[None].expand(h, -1), (r.clamp(.5, H - .5) / H * 2 - 1)[:, None].expand(-1, wd)], -1)
        return ((F.grid_sample(p[None, None], grid[None], mode='bilinear', padding_mode='border', align_corners=False)[0, 0] > .5) & ok).cpu().numpy()


class LIGH(nn.Module):
    def __init__(self, tokens, springs, reader, across):
        super().__init__()
        self.tokens, self.springs, self.reader, self.across = tokens, springs, reader, across
        self.detail = 256                                                        # longer side of the picture shown to the network (0: all of it); the locked configuration uses 256
        self.register_buffer('legible', torch.zeros(14))                         # see holds()

    @property
    def device(self):
        return self.legible.device

    @classmethod
    def load(cls, path, backbone_weights=None, device='cuda' if torch.cuda.is_available() else 'cpu'):
        c = torch.load(path, map_location='cpu', weights_only=True)
        a = c['config']
        tokens = FrozenTokens(a['backbone'], a['extra'], backbone_weights)
        net = cls(tokens, Springs(tokens.width, beta=a['beta'], rho=a['rho'], trunk=not a['shared']), Reader(tokens.width), Across())
        for name in ('springs', 'reader', 'across'):
            getattr(net, name).load_state_dict(c[name])
        net.detail, net.legible = a.get('detail', 256), torch.tensor(a['legible'])
        return net.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def look(self, image, click, looks=len(ZOOMS)):
        """First click. looks: how many zooms may be taken at most."""
        image = np.ascontiguousarray(image)
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f'expected an H x W x 3 uint8 RGB image, got {image.dtype} {image.shape}')
        return Scene(self, image, max(1, min(looks, len(ZOOMS)))).click(click)

    def segment(self, image, click, **kw):
        return self.look(image, click, **kw).answer()
