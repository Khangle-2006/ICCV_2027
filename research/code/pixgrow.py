"""The same elastic system one level down: pixels instead of tokens. Neighbouring pixels are joined by springs that are stiff where the colour
does not change; every pixel is anchored to what its token said. Only a band around the border moves. Batched conjugate gradients."""
import torch, torch.nn.functional as F
DIR = ((0, 1), (1, 0), (1, 1), (1, -1))


def shift(x, dy, dx):
    """x moved so that position i holds the value of its neighbour i + (dy, dx); zero outside"""
    H, W = x.shape[-2:]; y = torch.zeros_like(x); ys, xs = slice(max(0, dy), H + min(0, dy)), slice(max(0, dx), W + min(0, dx)); yd, xd = slice(max(0, -dy), H + min(0, -dy)), slice(max(0, -dx), W + min(0, -dx)); y[..., yd, xd] = x[..., ys, xs]; return y


def lab(x):
    """B,3,H,W in 0..1 -> CIE Lab / 100"""
    x = torch.where(x > .04045, ((x + .055) / 1.055).clamp_min(0) ** 2.4, x / 12.92); M = torch.tensor([[.412453, .357580, .180423], [.212671, .715160, .072169], [.019334, .119193, .950227]], device=x.device); z = torch.einsum('ij,bjhw->bihw', M, x) / torch.tensor([.950456, 1., 1.088754], device=x.device)[None, :, None, None]; f = torch.where(z > .008856, z.clamp_min(1e-8) ** (1 / 3), 7.787 * z + 16 / 116); return torch.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1) / 100


def wider(x, r):
    """largest value in a square of 2r+1 pixels (rows first, then columns)"""
    return F.max_pool2d(F.max_pool2d(x, (2 * r + 1, 1), 1, (r, 0)), (1, 2 * r + 1), 1, (0, r))


def grow_pixels(img, f0, region, live, beta=2000., lam=.1, band=14, iters=80, pin=None, near=None):
    """img B,3,H,W (Lab/100) ; f0 B,H,W soft prior in 0..1 ; region B,H,W bool ; live B,H,W bool (inside the frame) -> B,H,W potential"""
    m = region.float()[:, None]; dil = wider(m, band)[:, 0] > 0; ero = -wider(-m, band)[:, 0] > 0; unk = (dil & ~ero & live); fix = ero.float()
    if pin is not None: unk = (unk | (near & live)) & (pin < 0); fix = torch.where(pin >= 0, (pin == 1).float(), torch.where(unk, torch.zeros_like(fix), fix))      # clicks are held at 1 or 0; a disc around each may change
    if img.is_cuda: return solve(img, f0, unk, fix, live, beta, lam, iters)
    out = fix.clone()                                                                             # processor: one region after the other, only the part of the frame in which something can change
    for b in range(len(unk)):
        r, c = unk[b].any(1).nonzero()[:, 0], unk[b].any(0).nonzero()[:, 0]
        if len(r): q = (slice(b, b + 1), slice(max(0, int(r[0]) - 1), int(r[-1]) + 2), slice(max(0, int(c[0]) - 1), int(c[-1]) + 2)); out[q] = solve(img[q[0], :, q[1], q[2]], f0[q], unk[q], fix[q], live[q], beta, lam, iters)
    return out


def solve(img, f0, unk, fix, live, beta, lam, iters):
    """conjugate gradients for the free pixels (unk); the others are held at fix"""
    ws = []
    for dy, dx in DIR: d2 = ((shift(img, dy, dx) - img) ** 2).sum(1); ok = live & (shift(live.float(), dy, dx) > 0); ws.append(torch.exp(-beta * d2) / (dy * dy + dx * dx) ** .5 * ok)
    def nb(x):                                                                                    # sum over the 8 neighbours of w_ij x_j
        s = 0
        for w, (dy, dx) in zip(ws, DIR): s = s + w * shift(x, dy, dx) + shift(w * x, -dy, -dx)
        return s
    deg = nb(torch.ones_like(fix)) + lam; u = unk.float(); rhs = u * (lam * f0 + nb(fix)); x = u * f0; A = lambda v: u * (deg * v - nb(v)); r = rhs - A(x); z = r / deg; p = z; rz = (r * z).sum((1, 2), keepdim=True)
    for _ in range(iters): Ap = A(p); al = rz / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12); x = x + al * p; r = r - al * Ap; z = r / deg; rn = (r * z).sum((1, 2), keepdim=True); p = z + rn / rz.clamp_min(1e-12) * p; rz = rn
    return torch.where(unk, x, fix)
