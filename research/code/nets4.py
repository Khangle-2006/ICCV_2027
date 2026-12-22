"""Other parts: springs learned from motion (the growth order), and the unstructured poke decoder used as a control."""
import math
import torch, torch.nn as nn, torch.nn.functional as F
import gh


class SpringHead(nn.Module):
    """log W_ij = beta (cos(u_i,u_j) - 1) + a_i + a_j - |e_i - e_j|^2 ; anchors rho_i = rho exp(k_i). Zero at the start = untrained springs."""

    def __init__(s, din=384, d=128, trunk=2, k=32, beta=10.0, sigma=2.0, rho=0.01, gamma=0.3):
        super().__init__(); s.trunk = gh.Trunk(din, d, trunk); s.e = nn.Linear(d, k + 2); nn.init.zeros_(s.e.weight); nn.init.zeros_(s.e.bias); s.beta, s.sigma, s.rho, s.gamma = beta, sigma, rho, gamma
        s.loga = nn.Parameter(torch.tensor(math.log(1.0)))

    def forward(s, u, g_h, g_w, h=None):
        g = gh.geom(g_h, g_w, s.sigma, u.device); o = s.gamma * s.e(s.trunk(u, g_h, g_w) if h is None else h); e, a, k = o[..., :-2], o[..., -2], o[..., -1]
        sq = (e ** 2).sum(-1); lw = s.beta * (u @ u.transpose(1, 2) - 1) + a[:, :, None] + a[:, None] - (sq[:, :, None] + sq[:, None] - 2 * e @ e.transpose(1, 2)).clamp_min(0)
        return torch.exp(lw.clamp(max=6.0)) * g['G'], s.rho * torch.exp(k.clamp(-5, 5)), (sq + a ** 2 + k ** 2).mean()


def order_loss(R, llr, ks, order, iou, w, alpha):
    """push co-moving tokens above and the others below the response at the prefix that best matches the evidence (that
    threshold is a constant): the loss only cares about the order, not about the absolute scale of the response."""
    lr = R.clamp_min(1e-12).log(); kb = ks[iou.argmax(-1)]; th = lr.gather(2, order.gather(2, (kb - 1)[..., None])).detach(); m = torch.sigmoid(llr); c = (2 * m - 1).abs()
    p = c * m; n = c * (1 - m); l = F.binary_cross_entropy_with_logits(alpha * (lr - th), (m > .5).float(), reduction='none')
    l = 0.5 * (l * p).sum(-1) / p.sum(-1).clamp_min(1) + 0.5 * (l * n).sum(-1) / n.sum(-1).clamp_min(1); return (l * w).sum() / w.sum().clamp_min(1e-6)


class PokeDecoder(nn.Module):
    """Control without the growth order: full attention over all tokens, conditioned on the poke, one logit per token.
    walk=True also gives it the response of the untrained springs as an input feature."""

    def __init__(s, din=384, d=128, trunk=2, layers=3, walk=False, drop=0.1):
        super().__init__(); s.walk = walk; s.trunk = gh.Trunk(din, d, trunk); s.pk = nn.Linear(d, d); s.mix = nn.Linear(d, d); s.f = nn.Sequential(nn.Linear(6 + int(walk), d), nn.GELU(), nn.Linear(d, d)); s.n = nn.LayerNorm(d); s.tr = gh.tower(d, 4, layers, drop); s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(s, u, g_h, g_w, pokes, R=None):
        B, P = pokes.shape; h = s.trunk(u, g_h, g_w); N, d = h.shape[1:]; pos = gh.grid_pos(g_h, g_w, u.device); r = (pos[None, None] - pos[pokes][:, :, None]) / 16; q = r.norm(dim=-1, keepdim=True); hp = h.gather(1, pokes[..., None].expand(-1, -1, d)); up = u.gather(1, pokes[..., None].expand(-1, -1, u.shape[-1]))
        f = [r, q, torch.exp(-q * 4), (torch.einsum('bnc,bpc->bpn', u, up)[..., None]), (q < 1e-6).float()]
        if s.walk: f.append(R.clamp_min(1e-12).log()[..., None] / 6)
        x = h[:, None] + s.mix(h[:, None] * s.pk(hp)[:, :, None]) + s.f(torch.cat(f, -1)); return s.o(s.tr(s.n(x).reshape(B * P, N, d)))[..., 0].reshape(B, P, N)


def mask_loss(logit, llr, w):
    """BCE + soft Dice against the soft motion evidence, weighted by its confidence"""
    m = torch.sigmoid(llr); c = (2 * m - 1).abs(); t = (m > .5).float(); b = (F.binary_cross_entropy_with_logits(logit, t, reduction='none') * c).sum(-1) / c.sum(-1).clamp_min(1)
    p = torch.sigmoid(logit); di = 1 - (2 * (p * t * c).sum(-1) + 1) / ((p * c).sum(-1) + (t * c).sum(-1) + 1); return ((b + di) * w).sum() / w.sum().clamp_min(1e-6)
