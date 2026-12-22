"""A trained single-look reader (springs + growth + reading) behind one call; loads round 4 and round 5 checkpoints."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import os, sys; sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, gh, nets9 as n9, backbones
OUT = BIG + '/out'; dev = 'cuda'


def find(S, n): return next(p for p in (n, f'{OUT}/{n}.pt', f'{S}/r4/out/{n}.pt') if os.path.isfile(p))


class Read:
    def __init__(s, S, name, half=True):
        c = torch.load(find(S, name), map_location=dev, weights_only=False); a = s.a = c['args']; s.bb = backbones.Tokens(S, a.get('backbone', 'dinov2_s'), half=half, extra=[int(v) for v in str(a.get('extra', '')).split('+') if v], px=bool(a.get('px', 0) or a.get('bars', 0))).to(dev); s.ps = s.bb.ps
        kw = dict(d=a['d'], trunk=a['trunk'], din=s.bb.din + (backbones.NPX if a.get('px', 0) else 0)); sd = list(c['sd']); s.halt = n9.Reader(clicks='nk.weight' in sd[0], second='q2.0.weight' in sd[0], use=(a.get('curves', 1), a.get('content', 1)), bars=bool(a.get('bars', 0)), belief='none.weight' in sd[0], peek=a.get('peek', 0), layers=a['layers'], content=True, causal=True, jepa=0, latin=False, **kw).to(dev).eval(); s.halt.load_state_dict(sd.pop(0)); s.share = bool(a.get('share', 0)); s.order = n9.Springs(rho=a['rho'], beta=a.get('beta', 10.0), **kw).to(dev).eval(); s.order.trunk = torch.nn.Identity() if s.share else s.order.trunk; s.order.load_state_dict(sd.pop(0)); s.gamma = a.get('gamma', None if 'nk.weight' in c['sd'][0] else .5)

    def springs(s, u, f, g1, g2):
        h = s.halt.trunk(f, g1, g2) if s.share else None; W, rho, _ = s.order(u, g1, g2, f=f, h=h); return W, rho, h

    def read(s, u, f, g1, g2, pk, edge, sys=None, R=None, clicks=None):
        """pk: B,P ; edge: B,P,4 (is the frame cut at the top, bottom, left, right border of the window?) -> Growth, readings"""
        W, rho, h = s.springs(u, f, g1, g2) if sys is None else sys; i = {} if clicks is None else dict(zip(('idx', 'sign', 'valid'), clicks))
        if R is None: R = n9.respond(W, rho, pk) if clicks is None else n9.respond_clicks(W, rho, *clicks, s.gamma)
        gr = n9.Grown(u, g1, g2, pk, W, R, f=f, **i); q = s.halt(gr, h=h)[0]; return gr, dict(z=s.halt.state, q=q, w=flags(gr, edge))


def flags(gr, edge):
    """does the region touch each border of the window, and is the frame cut there?"""
    M = gr.one_hot(); N, g2, g1 = gr.N, gr.gw, gr.gh; yy = torch.arange(N, device=M.device) // g2; xx = torch.arange(N, device=M.device) % g2; bd = torch.stack([yy == 0, yy == g1 - 1, xx == 0, xx == g2 - 1]).float(); touch = (torch.einsum('bpkn,cn->bpkc', M, bd).cumsum(2) > 0).float(); cut = touch * edge[:, :, None]; return torch.cat([touch, cut, cut.amax(-1, keepdim=True)], -1)
