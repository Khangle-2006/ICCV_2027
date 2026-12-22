"""Frozen backbones behind one interface: image in 0..1 (T ps x T ps pixels) -> unit-length tokens, one per patch."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import os, torch, torch.nn as nn, torch.nn.functional as F
D = BIG + '/weights'
SPEC = {   # name: (timm model, weight file, patch size, width)
    'dinov2_s': ('vit_small_patch14_reg4_dinov2.lvd142m', '{S}/data/dinov2_vits14_reg4.safetensors', 14, 384),
    'dinov2_b': ('vit_base_patch14_reg4_dinov2.lvd142m', D + '/dinov2_vitb14_reg4.safetensors', 14, 768),
    'dinov3_s': ('vit_small_patch16_dinov3.lvd1689m', D + '/dinov3_vits16.safetensors', 16, 384),
    'dinov3_sp': ('vit_small_plus_patch16_dinov3.lvd1689m', D + '/dinov3_vitsplus16.safetensors', 16, 384),
    'dinov3_b': ('vit_base_patch16_dinov3.lvd1689m', D + '/dinov3_vitb16.safetensors', 16, 768),
    'pe_s': ('vit_pe_spatial_small_patch16_512.fb', D + '/pe_spatial_s16.safetensors', 16, 384),
    'tips_b': ('vit_base_patch14_reg1_tipsv2.webli', D + '/tipsv2_b14.safetensors', 14, 768),
}


NPX = 83                                                                                            # numbers per token that describe its own pixels


def local(x, ps):
    """What the frozen tokens do not say: the pixels of every token themselves, and the image contours between neighbouring tokens.
    x: B,3,H,W in 0..1 -> B,N,83 (colours and gradients in 4 x 4 cells, colour against the window) and B,N,2 (strength of the contour that has to
    be crossed on the way to the token on the right and to the token below, relative to the mean of the window)"""
    import pixgrow as pg; L = pg.lab(x); B, _, H, W = L.shape; g1, g2 = H // ps, W // ps; N = g1 * g2; c = 4; cell = lambda t: F.adaptive_avg_pool2d(t, (g1 * c, g2 * c)).reshape(B, -1, g1, c, g2, c).permute(0, 2, 4, 1, 3, 5).reshape(B, N, -1); m = F.avg_pool2d(L, ps).flatten(2).transpose(1, 2)
    dx = F.pad((L[..., 1:] - L[..., :-1]).norm(dim=1), (0, 1)); dy = F.pad((L[:, :, 1:] - L[:, :, :-1]).norm(dim=1), (0, 0, 0, 1)); unit = lambda t: t / (t ** 2).mean((1, 2), keepdim=True).sqrt().clamp_min(1e-4) / t.shape[-1] ** .5
    col = cell(L) - m.repeat_interleave(c * c, 2); gr = cell(torch.stack([dx, dy], 1)); px = torch.cat([unit(col), unit(gr), unit(m - m.mean(1, keepdim=True))], -1) / 3 ** .5
    h = ps // 2; a = F.pad(dx, (0, ps))[:, :, h:h + W]; a = a.reshape(B, g1, ps, g2, ps).amax(4).mean(2); b = F.pad(dy, (0, 0, 0, ps))[:, h:h + H]; b = b.reshape(B, g1, ps, g2, ps).amax(2).mean(3); bar = torch.stack([a, b], -1).reshape(B, N, 2); return px, bar / bar.mean((1, 2), keepdim=True).clamp_min(1e-5)


class Tokens(nn.Module):
    """forward -> (u, f): u the unit-length tokens of the last layer (affinity, curves), f what the small trunks may read: u, or u next to the
    unit-length tokens of some earlier layers of the same forward pass (extra = block numbers)"""
    def __init__(s, S, name='dinov2_s', half=True, extra=(), px=False):
        super().__init__(); s.px = px; import timm, safetensors.torch as st; model, f, s.ps, s.dim = SPEC[name]; s.name, s.half, s.extra = name, half, tuple(extra); s.din = s.dim * (1 + len(s.extra))
        m = timm.create_model(model, pretrained=False, num_classes=0, dynamic_img_size=True); sd = st.load_file(f.format(S=S)); miss = m.load_state_dict(sd, strict=False); bad = [k for k in miss.missing_keys if 'head' not in k and 'attn_pool' not in k]; assert not bad, bad[:5]
        s.vit = m.eval().requires_grad_(False); s.npre = m.num_prefix_tokens; c = m.pretrained_cfg; s.register_buffer('mean', torch.tensor(c['mean'])[None, :, None, None]); s.register_buffer('std', torch.tensor(c['std'])[None, :, None, None])

    @torch.no_grad()
    def forward(s, x):
        if not s.px: return s.tokens(x)
        u, f = s.tokens(x); return u, torch.cat([f, *local(x.clamp(0, 1).float(), s.ps)], -1)                # layers | pixels | contours

    def tokens(s, x):
        x = (x.clamp(0, 1) - s.mean) / s.std
        with torch.autocast('cuda', dtype=torch.float16, enabled=s.half):
            if not s.extra: u = F.normalize(s.vit.forward_features(x)[:, s.npre:].float(), dim=-1); return u, u
            n = len(s.vit.blocks) - 1; L = s.vit.forward_intermediates(x, indices=[*s.extra, n], norm=True, output_fmt='NLC', intermediates_only=True)
        L = [F.normalize(t.float(), dim=-1) for t in L]; return L[-1], torch.cat([L[-1], *L[:-1]], -1)
