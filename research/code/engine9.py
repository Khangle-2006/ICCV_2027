"""Round 5 inference for batches of objects on arbitrary images: look, grow, believe, decide, grow pixels - with one or several clicks.

    m = Model(S, reader, stage2); st = m.start(images, im, clicks)       # clicks: list (per object) of (x, y, sign), x and y in fractions
    out = m.answer(st); m.click(st, new)                                 # new: one (x, y, sign) or None per object; costs one triangular solve per look
"""
import sys, os, math, time; from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2, torch, torch.nn.functional as F
import reader9, nets9 as n9, pixgrow as pg, sets5
from engine import window, resize, base_grid
dev = 'cuda'; ZO = (1., 1.5, 2., 3.); PIX = dict(beta=2000., lam=.01, band=14, slope=4., iters=30, r=4, reach=2); CAUTION = .3; DOUBT = float(os.environ.get('DOUBT', .1))             # chance that a reply about one token contradicts the best stop (real regions are not members of the chain)


def plain(a, side):
    """the image with no more detail than the training frames: longer side at most `side` pixels (the pixel step still sees the full image)"""
    h, w = a.shape[:2]; f = side / max(h, w) if side else 1.
    return a if f >= 1 else cv2.resize(a, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)


def belief(q, ks):
    """values q (.., L, K) of nested regions with sizes ks (L, K) -> p >= 0 over the stops, Lam = min(size) / max(size). q = p Lam for some p >= 0 exactly if s q(s) is concave and does not fall
    as a function of s^2 (value 0 at 0), and p sits at its bends. Predicted values need not be of this form: they are replaced by the least curve of this form that is nowhere below them, a concave
    hull. It has the same maximum, at the same stop. sum(p) < 1: what no stop expresses"""
    s = ks.double(); Lam = (torch.minimum(s[:, :, None], s[:, None]) / torch.maximum(s[:, :, None], s[:, None])).float(); live = torch.diff(s, dim=-1, prepend=s[..., :1] * 0) > 0; o = torch.zeros_like(s[..., :1]); x = torch.cat([o, s ** 2], -1); ok = torch.cat([torch.ones_like(live[..., :1]), live], -1)
    f = torch.cat([o.expand(*q.shape[:-1], 1), (s * q.double()).masked_fill(~live, 0)], -1).cummax(-1)[0]                                  # never falling
    dx = x[..., None, :] - x[..., :, None]; pair = (dx > 0) & ok[..., None, :] & ok[..., :, None]; sl = ((f[..., None, :] - f[..., :, None]) / dx.clamp_min(1e-9)).masked_fill(~pair, -1e18)      # slope from point i to a later point j
    up = sl.flip(-1).cummax(-1)[0].flip(-1); n = f.shape[-1]; i = torch.arange(n, device=q.device); up = up.masked_fill(~((i[:, None] < i[None]) & ok[..., :, None]), 1e18); m = up.amin(-2)[..., 1:].masked_fill(~live, 0)            # slope of the hull on the piece that ends at stop k
    nx = m.masked_fill(~live, 0).flip(-1).cummax(-1)[0].flip(-1); nx = torch.cat([nx[..., 1:], torch.zeros_like(nx[..., :1])], -1); return (s * (m - nx) * live).clamp_min(0).float(), Lam                  # slopes do not increase, so the next one is the largest of all later ones


def legible(tok, best, n=14, top=1200.):
    """how well a chain can hold a thing that covers so many tokens of its look: mean best IoU per bin of log size over pokes and looks (tok, best: N x L) -> n numbers. Measured on the training pokes"""
    k = (tok.float().clamp(1, top - 1).log() / math.log(top) * n).long().clamp(0, n - 1); use = tok >= 1; c = torch.zeros(tok.shape[1], n)
    for l in range(tok.shape[1]):
        for j in range(n): m = (k[:, l] == j) & use[:, l]; c[l, j] = best[:, l][m].float().mean() if m.sum() > 30 else float('nan')
    c = torch.nanmean(c, 0); i = int(c.argmax()); return torch.cat([c[:i + 1].flip(0).cummin(0)[0].flip(0), c[i:].cummin(0)[0][1:]])                  # one peak: smaller and larger things are not easier


def holds(c, tokens, top=1200.):
    """that curve at any number of tokens (linear in the log between the centres of the bins)"""
    n = len(c); x = (tokens.float().clamp(1, top - 1).log() / math.log(top) * n - .5).clamp(0, n - 1); i = x.floor().long().clamp(max=n - 2); w = x - i; c = c.to(x); return c[i] * (1 - w) + c[i + 1] * w


def next_answer(p, Lam, have, dead):
    """the stop that adds most to the expected IoU of the best answer so far; have (.., l): IoU of the best answer so far with stop l"""
    return torch.einsum('bl,bkl->bk', p, torch.maximum(Lam, have[:, None])).masked_fill(dead, -1).argmax(1)


def best_question(p, lam, size, closed):
    """The ring whose membership, once known, leaves the highest expected IoU. p: belief over the stops, size: their sizes, closed: rings that
    cannot be asked about -> ring (None: nothing to ask), chance of yes, value now, value after; all relative to the mass of p. A reply splits the
    belief between two neighbouring stops a, b that carry some of it, so every split can be tried. All rings between a and b split it in the same
    way; the one that holds the token of rank sqrt(size_a size_b) is asked, where the reply depends least on where exactly the two regions end."""
    total = max(float(p.sum()), 1e-12)
    on, w = np.flatnonzero(p > 1e-3 * total), p[:, None] * lam                    # w[l, k]: what stop k earns if the thing ends at l
    ring, chance, now, after = None, 0.0, float(w.sum(0).max()) / total, -1.0
    for a, b in zip(on[:-1], on[1:]):
        free = [r for r in range(a + 1, b + 1) if not closed[r]]
        if free:
            no, yes = w[:b].sum(0), w[b:].sum(0)
            v = float(((1 - DOUBT) * yes + DOUBT * no).max() + ((1 - DOUBT) * no + DOUBT * yes).max()) / total
            if v > after + 1e-6:
                half = math.sqrt(size[a] * size[b])
                ring, after = min((r for r in free if size[r] >= half), default=free[-1]), v
                chance = float((1 - 2 * DOUBT) * p[b:].sum() / total + DOUBT)
    return ring, chance, now, after


def plan(p, Lam, m):
    """p: B x K belief over the stops of one chain -> the m stops with the highest expected best IoU (exact: optimal cells are intervals, so a dynamic programme over intervals finds them) -> B x m"""
    n, K = p.shape; d = p.device; V = torch.zeros(n, K, K, device=d); A = torch.zeros(n, K, K, dtype=torch.long, device=d); C = torch.cumsum(p[:, :, None] * Lam, 1); g = torch.arange(n, device=d)
    for i in range(K): V[:, i, i:], A[:, i, i:] = (C[:, i:] - (C[:, i - 1:i] if i else 0)).max(2)                        # best single answer for the cells i..j
    W = V[:, 0].clone(); back = []; tri = torch.triu(torch.ones(K, K, dtype=torch.bool, device=d))[1:]
    for r in range(1, m): w, i = (W[:, :-1, None] + V[:, 1:]).masked_fill(~tri, -1).max(1); ok = w > W; back.append(torch.where(ok, i + 1, torch.zeros_like(i))); W = torch.where(ok, w, W)
    j = torch.full((n,), K - 1, device=d); out = []
    for b in reversed(back): s = b[g, j]; out.append(A[g, s, j]); j = torch.where(s > 0, s - 1, torch.zeros_like(j))
    return torch.stack(out + [A[g, 0, j]], 1)


def load_across(S, path):
    from stage9 import Across; c = torch.load(path, map_location=dev, weights_only=False); sd = c['sd']; a = c['args']; net = Across(int(a['d']), int(a['layers']), drop=0., din=sd['st.weight'].shape[1], own='own.0.weight' in sd, twoheads='qi.0.weight' in sd, imag='ans.0.weight' in sd).to(dev).eval(); net.load_state_dict(sd); return net


class Model:
    def __init__(s, S, reader, stage2=None, zooms=ZO, half=True, detail=float(os.environ.get('CAP', 0)), grade=float(os.environ.get('CAPG', 0))):
        s.detail, s.grade = detail, grade; s.R = reader9.Read(S, reader, half=half); s.gamma = s.R.gamma; s.ps = s.R.ps; s.zooms = zooms; s.pool = ThreadPoolExecutor(int(os.environ.get('CPU', 6))); s.net = s.curve = None; s.tau = float(os.environ.get('TAU', 0)) if os.environ.get('LOOKS', 'belief') == 'belief' else None               # LOOKS=all: always every look
        if stage2:
            p = reader9.find(S, stage2); c = torch.load(p, map_location='cpu', weights_only=False)
            if 'reader' in c.get('args', {}) and 'reader' not in c: from engine import load_stage2; f = load_stage2(p); s.net = lambda x, seen, ks, zo: f(x, seen, ks, zo)[0]
            else: s.net = load_across(S, p)
            s.curve = torch.as_tensor(c['legible'], dtype=torch.float32, device=dev) if c.get('legible') is not None else None

    # ------------------------------------------------------------ looks
    @torch.no_grad()
    def start(s, images, im, clicks, shape=None):
        """objects of one batch must live on frames with the same token grids; windows are centred on the first click"""
        B = len(im); cen = np.array([c[0][:2] for c in clicks], np.float64); ps = s.ps; st = dict(B=B, images=images, im=im, L=[], clicks=[[] for _ in range(B)], cen=cen)
        for z in s.zooms:
            low = {int(i): plain(images[i], s.detail * z ** s.grade) for i in set(np.asarray(im).tolist())}
            w = np.array([window(images[i].shape, c, z, ps) for i, c in zip(im, cen)]); th, tw = int(w[0, 4]), int(w[0, 5]); assert (w[:, 4:] == w[0, 4:]).all(); u_, inv = np.unique(np.concatenate([np.asarray(im)[:, None], w], 1), axis=0, return_inverse=True); inv = inv.reshape(-1)
            key = sorted({(int(q[0]), int(q[3]), int(q[4])) for q in u_}); fr = dict(zip(key, s.pool.map(lambda k: resize(images[k[0]], k[1], k[2]), key))); C = X = np.stack([fr[(int(q[0]), int(q[3]), int(q[4]))][q[1]:q[1] + th * ps, q[2]:q[2] + tw * ps] for q in u_])
            if any(low[k[0]].shape != images[k[0]].shape for k in key): fl = dict(zip(key, s.pool.map(lambda k: resize(low[k[0]], k[1], k[2]), key))); X = np.stack([fl[(int(q[0]), int(q[3]), int(q[4]))][q[1]:q[1] + th * ps, q[2]:q[2] + tw * ps] for q in u_])
            u, f = s.R.bb(torch.from_numpy(X).to(dev).permute(0, 3, 1, 2).float() / 255); W, rho, h = s.R.springs(u, f, th, tw); fac = torch.linalg.cholesky(n9.system(W, rho)); i = torch.from_numpy(inv).to(dev)
            edge = torch.from_numpy(np.stack([w[:, 0] > 2, w[:, 0] < w[:, 2] - th * ps - 2, w[:, 1] > 2, w[:, 1] < w[:, 3] - tw * ps - 2], 1).astype(np.float32)).to(dev)
            st['L'].append(dict(w=w, win=torch.from_numpy(w).to(dev), th=th, tw=tw, C=C, inv=inv, i=i, u=u, f=f, W=W, rho=rho, h=h, fac=fac, edge=edge, X=[], idx=[], sign=[], valid=[], ok=np.ones(B, bool), zoom=math.sqrt(float(w[0, 2]) / ps * float(w[0, 3]) / ps / np.prod(base_grid(*images[im[0]].shape[:2])))))
        for k in range(max(len(c) for c in clicks)): s.click(st, [c[k] if k < len(c) else None for c in clicks])
        return st

    @torch.no_grad()
    def click(s, st, new):
        """add one click per object (or None): one more column of the inverse per look"""
        for b, c in enumerate(new):
            if c is not None: st['clicks'][b].append(tuple(c))
        for l in st['L']:
            w, ps = l['w'], s.ps; th, tw, B = l['th'], l['tw'], st['B']; idx, sg, va = np.zeros(B, int), np.ones(B, np.float32), np.zeros(B, bool)
            for b, c in enumerate(new):
                if c is None: continue
                x, y, p = c; r, q = (y * w[b, 2] - w[b, 0]) / ps, (x * w[b, 3] - w[b, 1]) / ps; inside = (0 <= r < th and 0 <= q < tw) or not l['X']
                if not inside: l['ok'][b] &= not p; continue                                       # a look that misses a positive click cannot hold the answer
                t = int(np.clip(r, 0, th - 1)) * tw + int(np.clip(q, 0, tw - 1)); old = [int(i[b]) for i, v in zip(l['idx'], l['valid']) if v[b]]; idx[b], sg[b], va[b] = t, float(p), t not in old
            t = torch.from_numpy(idx).to(dev); E = torch.zeros(B, th * tw, 1, device=dev, dtype=torch.double); E[torch.arange(B), t] = 1.; fac = l['fac'] if len(l['fac']) == B and (l['inv'] == np.arange(B)).all() else None
            X = torch.cholesky_solve(E, fac if fac is not None else l['fac'][l['i']])[..., 0]; l['X'].append(X); l['idx'].append(idx); l['sign'].append(sg); l['valid'].append(va)

    def fork(s, st):
        """a copy that can go its own way from here; the looks (backbone, factors) are shared"""
        return dict(st, L=[dict(l, X=list(l['X']), idx=list(l['idx']), sign=list(l['sign']), valid=list(l['valid']), ok=l['ok'].copy()) for l in st['L']], clicks=[list(c) for c in st['clicks']], replies=list(st.get('replies', [])))

    # ------------------------------------------------------------ growth and belief
    @torch.no_grad()
    def read(s, st):
        if st.get('rd', (-1,))[0] == len(st['L'][0]['X']): return st['rd'][1]                  # nothing was clicked since the last reading
        out = []
        for l in st['L']:
            i = l['i']; T = lambda k: torch.from_numpy(np.stack(l[k], 1)).to(dev)[:, None]; idx, sg, va = T('idx'), T('sign'), T('valid'); R = n9.superpose(torch.stack(l['X'], -1), idx, sg, va, s.gamma); many = idx.shape[-1] > 1; W, f, u = l['W'][i], l['f'][i], l['u'][i]
            gr = n9.Grown(u, l['th'], l['tw'], idx[:, :, 0], W, R, f=f, **(dict(idx=idx, sign=sg, valid=va) if many else {})); q = s.R.halt(gr, h=None if l['h'] is None else l['h'][i])[0]; w = reader9.flags(gr, l['edge'][:, None]); npos = ((sg > 0) & va).sum(-1); out.append(dict(shell=gr.shell[:, 0], R=gr.R[:, 0], ks=gr.ks, q=q[:, 0], z=s.R.halt.state[:, 0], w=w[:, 0], bar=(gr.ks[None] < npos)))
        st['rd'] = (len(st['L'][0]['X']), out); return out

    @torch.no_grad()
    def looks(s, st, rd):
        """which looks are taken: the first one; then, as long as another look can hold the thing better than the look that is trusted now, the one that can hold it best. Both are expectations under the
        average belief of the looks taken so far: V(z) = sum_lk p_lk c(tokens that region k of look l covers in look z). -> B x L. (The looks are computed ahead of time in a batch; what is not taken is not used)"""
        if s.tau is None or s.curve is None or s.net is None or len(st['L']) < 2: return None
        n = len(st['L'][0]['X'])
        if st.get('seen', (-1,))[0] == n: return st['seen'][1]
        B, L = st['B'], len(st['L']); g = torch.arange(B, device=dev); ok = torch.from_numpy(np.stack([l['ok'] for l in st['L']], 1)).to(dev); seen = st['seen'][1].clone() if 'seen' in st else torch.arange(L, device=dev)[None].expand(B, L) == 0
        for _ in range(L - 1):
            v, ks, zo = s.values(st, rd, seen); q = torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)); l = q.amax(2).argmax(1); p = belief(q, ks)[0]; t = ks.float() / zo[:, None].float() ** 2; V = torch.stack([(p * holds(s.curve, t * z ** 2)).sum((1, 2)) for z in zo.float()], 1) / p.sum((1, 2))[:, None].clamp_min(1e-9)
            w, j = V.masked_fill(seen | ~ok, -1).max(1); go = (w > 0) & (w - V[g, l] > s.tau)
            if not go.any(): break
            seen = seen.clone(); seen[g[go], j[go]] = True
        st['seen'] = (n, seen); return seen

    @torch.no_grad()
    def values(s, st, rd, seen=None):
        if seen is None: seen = s.looks(st, rd)
        x = {k: torch.stack([r[k] for r in rd], 1) for k in ('z', 'q', 'w')}; ks = torch.stack([r['ks'] for r in rd]); zo = torch.tensor([l['zoom'] for l in st['L']], device=dev); ok = torch.from_numpy(np.stack([l['ok'] for l in st['L']], 1)).to(dev); seen = ok if seen is None else (seen & ok)
        v = x['q'] - 100 * (x['w'][..., -1] > 0) if s.net is None else s.net(x, seen, ks, zo); return torch.where(seen[..., None] & ~torch.stack([r['bar'] for r in rd], 1), v, torch.full_like(v, -1e4)), ks, zo

    # ------------------------------------------------------------ questions: is this point part of it?
    @torch.no_grad()
    def shell_at(s, st, rd, pts):
        """stop at which the region of every look first contains the point (x, y) of every object; -1: the look does not show it -> B x L"""
        out = []
        for l, r in zip(st['L'], rd): w = l['win'].float(); ty, tx = ((pts[:, 1] * w[:, 2] - w[:, 0]) / s.ps).floor(), ((pts[:, 0] * w[:, 3] - w[:, 1]) / s.ps).floor(); ok = (ty >= 0) & (ty < l['th']) & (tx >= 0) & (tx < l['tw']); i = (ty.clamp(0, l['th'] - 1) * l['tw'] + tx.clamp(0, l['tw'] - 1)).long(); out.append(torch.where(ok, r['shell'].gather(1, i[:, None])[:, 0].long(), -1))
        return torch.stack(out, 1)

    @torch.no_grad()
    def informed(s, st, rd, v, ks, doubt=None):
        """values after the replies: in the belief of every look the stops that contradict a reply keep only the weight DOUBT; one belief for all looks, so nothing is renormalised look by look"""
        q = torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)); p, Lam = belief(q, ks); K = torch.arange(v.shape[-1], device=dev)[None, None]; keep = torch.ones_like(p); d = DOUBT if doubt is None else doubt
        for pts, yes, has in st.get('replies', []): sh = s.shell_at(st, rd, pts)[..., None]; y = yes[:, None, None]; agree = torch.where(sh < 0, ~y, (K >= sh) == y) | ~has[:, None, None]; keep = keep * torch.where(agree, 1 - d * has[:, None, None].float(), d)
        p2 = p * keep; return p2, p, Lam, torch.einsum('blk,lkm->blm', p2, Lam)

    @torch.no_grad()
    def ask(s, st, rd, v, ks, random=None, rule='value'):
        """the token to ask about -> points (x, y) as fractions, chance of yes, value now, value after. rule: 'value' (highest expected IoU once the reply is known, under the average belief of the looks taken),
        'half' (the reply splits that belief most evenly), 'own' (best_question: like 'value', under the belief of the trusted look alone), or random: a generator (any ring that splits the belief)"""
        p, _, Lam, u = s.informed(st, rd, v, ks); B, L, K = p.shape; look = (u if st.get('replies') else torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v))).amax(2).argmax(1).cpu().numpy(); P, LL, Z = p.double().cpu().numpy(), Lam.double().cpu().numpy(), ks.double().cpu().numpy(); told = [(s.shell_at(st, rd, pts).cpu().numpy(), has.cpu().numpy()) for pts, _, has in st.get('replies', [])]; pts = np.zeros((B, 2)); o = np.zeros((3, B))
        for i in range(B):
            l = look[i]; closed = np.diff(Z[l], prepend=0) <= 0
            for e, has in told:
                if has[i] and 0 <= e[i, l] < K: closed[e[i, l]] = True                              # K: a token that no stop holds
            q = P[i, l]; r, *o[:, i] = best_question(q, LL[l], Z[l], closed); up = q[::-1].cumsum()[::-1] / max(q.sum(), 1e-12); open_ = np.flatnonzero(~closed & (up > 1e-4) & (up < 1 - 1e-4))
            if rule != 'own' and not len(open_): r, o[0, i] = None, 0
            elif random is not None: r, *o[:, i] = s.pooled_question(st, rd, p[i], ks, l, i, open_, random)
            elif rule != 'own': r, *o[:, i] = s.pooled_question(st, rd, p[i], ks, l, i, open_, rule)
            a, w = st['L'][l], st['L'][l]['w'][i]; S_ = (rd[l]['shell'][i] == (-1 if r is None else r)).float().reshape(1, 1, a['th'], a['tw']); S_[0, 0, 0, 0] += 1e-3 * (S_.sum() == 0); n = F.avg_pool2d(F.pad(S_, (1, 1, 1, 1)), 3, 1) * (S_ > 0); j = int(n.argmax()); pts[i] = ((j % a['tw'] + .5) * s.ps + w[1]) / w[3], ((j // a['tw'] + .5) * s.ps + w[0]) / w[2]
        return torch.from_numpy(pts).to(dev), o[0], o[1], o[2]

    def pooled_question(s, st, rd, p, ks, l, i, rings, rule='value'):
        """a question under the beliefs of all looks, added on one scale of sizes. Candidates: the rings of the trusted look, each asked about through its innermost token. rule: 'value', 'half' (the first of the rings that split the belief most evenly), 'mid' (the middle one of them) or a random generator -> ring, chance of yes, value now, value after"""
        L, K = p.shape; a, w = st['L'][l], st['L'][l]['w'][i]; R_ = torch.as_tensor(rings, device=dev); S_ = (rd[l]['shell'][i][None] == R_[:, None]).float().reshape(1, len(rings), a['th'], a['tw']); n = (F.avg_pool2d(F.pad(S_, (1, 1, 1, 1)), 3, 1) * S_)[0].flatten(1); j = n.argmax(1); has = S_[0].flatten(1).any(1)
        if not bool(has.any()): return None, 0., 0., 0.
        x, y = ((j % a['tw']).double() + .5) * s.ps + float(w[1]), ((j // a['tw']).double() + .5) * s.ps + float(w[0]); x, y = x / float(w[3]), y / float(w[2]); e = []
        for m, q in zip(st['L'], rd): v = m['win'][i].double(); ty, tx = ((y * v[2] - v[0]) / s.ps).floor(), ((x * v[3] - v[1]) / s.ps).floor(); ok = (ty >= 0) & (ty < m['th']) & (tx >= 0) & (tx < m['tw']); e.append(torch.where(ok, q['shell'][i][(ty.clamp(0, m['th'] - 1) * m['tw'] + tx.clamp(0, m['tw'] - 1)).long()].long(), torch.full_like(j, 999)))
        e = torch.stack(e, 1); zo = torch.tensor([m['zoom'] for m in st['L']], device=dev); b = (ks.float() / zo[:, None].float() ** 2).reshape(-1); La = torch.minimum(b[:, None], b[None]) / torch.maximum(b[:, None], b[None]); yes = (torch.arange(K, device=dev)[None, None] >= e[..., None]).reshape(len(rings), -1).float(); P = p.reshape(-1).float(); tot = P.sum().clamp_min(1e-9); U, N = (P * yes) @ La, (P * (1 - yes)) @ La
        val = ((1 - DOUBT) * U + DOUBT * N).amax(1) + ((1 - DOUBT) * N + DOUBT * U).amax(1); val = torch.where(has, val, torch.zeros_like(val)) / tot; now = (P @ La).max() / tot
        if rule == 'value' and val.max() < now + 1e-3: return None, 0., 0., 0.                      # no reply is expected to add anything
        share = (P * yes).sum(1) / tot; even = torch.where(has, (share - .5).abs(), torch.full_like(share, 9))
        if rule == 'mid': good = torch.nonzero(even <= even.min() + 1e-3)[:, 0]; z = ks[l][R_[good]].double(); g = int(good[int((z * z >= z[0] * z[-1]).float().argmax())]); return int(R_[g]), float(((1 - 2 * DOUBT) * (P * yes[g]).sum() / tot) + DOUBT), float(now), float(val[g])               # halving, but among rings that split the belief alike the middle one, as in our own rule
        good = torch.nonzero(val >= val.max() - 1e-3)[:, 0]; z = ks[l][R_[good]].double(); g = good[int((z * z >= z[0] * z[-1]).float().argmax())] if rule == 'value' else torch.where(has, (share - .5).abs(), torch.full_like(share, 9)).argmin() if rule == 'half' else int(rule.choice(np.flatnonzero(has.cpu().numpy())))                     # rings that split the belief alike: the middle one (the first whose size reaches the geometric mean of the first and the last)
        return int(R_[g]), float(((1 - 2 * DOUBT) * (P * yes[g]).sum() / tot) + DOUBT), float(now), float(val[g])

    def reply(s, st, pts, yes, has=None):
        st.setdefault('replies', []).append((pts, torch.as_tensor(yes, device=dev, dtype=torch.bool), torch.ones(st['B'], dtype=torch.bool, device=dev) if has is None else torch.as_tensor(has, device=dev)))

    # ------------------------------------------------------------ pixels
    @torch.no_grad()
    def pixels(s, st, rd, l, k, token=False, cfg=PIX):
        """region k of look l of every object -> potential on the pixels of that look (padded), windows"""
        B, ps = st['B'], s.ps; Q = 32 * ps; L = torch.full((B, 32, 32), -27., device=dev); T = torch.zeros(B, device=dev); G = torch.zeros(B, 32, 32, dtype=torch.bool, device=dev); W = torch.zeros(B, 6, dtype=torch.long, device=dev); C = np.zeros((B, Q, Q, 3), np.uint8); pin = np.full((B, Q, Q), -1, np.int8); near = np.zeros((B, Q, Q), np.uint8)
        for b in range(B):
            a, r = st['L'][int(l[b])], rd[int(l[b])]; th, tw = a['th'], a['tw']; lr = r['R'][b].log(); g = r['shell'][b] <= int(k[b]); m = int(g.sum()); o = lr.sort(descending=True)[0]; T[b] = (o[m - 1] + o[min(m, len(o) - 1)]) / 2; L[b] = F.pad(lr.reshape(1, 1, th, tw), (0, 32 - tw, 0, 32 - th), mode='replicate')[0, 0]; G[b, :th, :tw] = g.reshape(th, tw); W[b] = a['win'][b]; c = a['C'][a['inv'][b]]; C[b, :c.shape[0], :c.shape[1]] = c
            if st['clicks'][b]:                                                                    # every click, also the first one, is held at its pixel
                for x, y, p in st['clicks'][b] + [(float(a_[b, 0]), float(a_[b, 1]), int(y_[b])) for a_, y_, h_ in st.get('replies', []) if bool(h_[b])]: q = (int(x * float(W[b, 3]) - float(W[b, 1]) + 1e-6), int(y * float(W[b, 2]) - float(W[b, 0]) + 1e-6)); cv2.circle(near[b], q, cfg['band'], 1, -1); cv2.circle(pin[b].view(np.uint8), q, cfg['r'], int(p), -1)
        tok = G.repeat_interleave(ps, 1).repeat_interleave(ps, 2)
        if token: return tok.float(), W
        T = T[:, None, None]; up = F.interpolate(torch.maximum(L, T - 3)[:, None], (Q, Q), mode='bicubic', align_corners=False)[:, 0]
        if cfg.get('reach'):                                                                       # a region of n tokens is left by at most sqrt(n) / reach tokens (at least one): where the response is flat over a whole thing, the interpolation would carry a small region all over it
            near_, far = G.float()[:, None], (G.sum((1, 2)).double().sqrt() / cfg['reach'] + .5).long().clamp_min(1)
            for t in range(int(far.max())): near_ = torch.where((t < far)[:, None, None, None], F.max_pool2d(near_, 3, 1, 1), near_)
            up = torch.where(near_[:, 0].repeat_interleave(ps, 1).repeat_interleave(ps, 2) > 0, up, T - 3)
        f0 = torch.sigmoid((up - T) * cfg['slope']); yy = torch.arange(Q, device=dev); live = (yy[None] < W[:, 4:5] * ps)[:, :, None] & (yy[None] < W[:, 5:6] * ps)[:, None]
        many = any(st['clicks']); return pg.grow_pixels(pg.lab(torch.from_numpy(C).to(dev).permute(0, 3, 1, 2).float() / 255), f0, f0 > .5, live, cfg['beta'], cfg['lam'], int(round(cfg['band'] * ps / 14)), iters=cfg['iters'], pin=torch.from_numpy(pin).to(dev) if many else None, near=torch.from_numpy(near).to(dev) > 0 if many else None), W

    @torch.no_grad()
    def to_frame(s, pot, W, h, w):
        y, x, H, W_, th, tw = W.T.float()[:, :, None]; ps = s.ps; Q = pot.shape[-1]; r = (torch.arange(h, device=dev)[None] + .5) * H / h - y; c = (torch.arange(w, device=dev)[None] + .5) * W_ / w - x; ok = ((r >= 0) & (r < th * ps))[:, :, None] & ((c >= 0) & (c < tw * ps))[:, None]
        r2, c2 = torch.minimum(r.clamp_min(.5), th * ps - .5), torch.minimum(c.clamp_min(.5), tw * ps - .5); g = torch.stack([(c2 / Q * 2 - 1)[:, None].expand(-1, h, -1), (r2 / Q * 2 - 1)[:, :, None].expand(-1, -1, w)], -1); return (F.grid_sample(pot[:, None], g, mode='bilinear', padding_mode='border', align_corners=False)[:, 0] > .5) & ok

    @torch.no_grad()
    def answer(s, st, size, token=False, seen=None, more=None):
        """-> boolean masks B x h x w on the GPU, dict(value, look, stop, v)"""
        rd = s.read(st); v, ks, zo = s.values(st, rd, seen); B, L, K = v.shape; v0 = v
        if st.get('replies'): v = torch.where(v > -1e3, s.informed(st, rd, v, ks)[3].clamp(1e-6, 1 - 1e-6).logit(), v)
        b = v.reshape(B, -1).argmax(1); l, k = b // K, b % K; g = torch.arange(B, device=dev); val = torch.sigmoid(v[g, l, k])
        if st.get('replies'): p2, p, _, u = s.informed(st, rd, v0, ks, CAUTION); val = (u[g, l, k] / (p2.sum(2) / p.sum(2).clamp_min(1e-9))[g, l].clamp_min(1e-6)).clamp(max=1)          # the value shown after replies: counted in full they would raise it about twice as fast as the true IoU rises
        pot, W = s.pixels(st, rd, l, k, token); return s.to_frame(pot, W, *size), dict(value=val, look=l, stop=k, v=v, rd=rd, ks=ks, zo=zo, v0=v0)


    @torch.no_grad()
    def several(s, st, size, m=3, how='gain', overlap=.5, token=False, cells=64):
        """m different answers: the best value first, then the region that adds most to the expected IoU of the best answer so far (how: 'gain' under the average belief of the looks taken, on one scale
        of sizes, 'look' under the belief of the trusted look alone), or (how='overlap') the best value among regions that overlap less than half with every earlier one -> m x B x h x w"""
        rd = s.read(st); v, ks, zo = s.values(st, rd); B, L, K = v.shape
        if how != 'overlap': return torch.stack([s.to_frame(*s.pixels(st, rd, l, k, token), *size) for l, k in s.gains(v, ks, zo, m, how != 'look')]), v
        c = (torch.arange(cells, device=dev) + .5) / cells; A = []
        for l, r in zip(st['L'], rd): w = l['win'].float(); ty = ((c[None] * w[:, 2:3] - w[:, 0:1]) / s.ps).floor(); tx = ((c[None] * w[:, 3:4] - w[:, 1:2]) / s.ps).floor(); ok = ((ty >= 0) & (ty < l['th']))[:, :, None] & ((tx >= 0) & (tx < l['tw']))[:, None]; i = (ty.clamp(0, l['th'] - 1)[:, :, None] * l['tw'] + tx.clamp(0, l['tw'] - 1)[:, None]).long(); sh = torch.where(ok, r['shell'].gather(1, i.reshape(B, -1)).reshape(B, cells, cells), 999).reshape(B, 1, -1); A.append(sh <= torch.arange(K, device=dev)[None, :, None])
        A = torch.cat(A, 1).float(); n = A.sum(-1); u = v.reshape(B, -1).clone(); b = torch.arange(B, device=dev); out = []
        for _ in range(m): j = u.argmax(1); pot, W = s.pixels(st, rd, j // K, j % K, token); out.append(s.to_frame(pot, W, *size)); i = torch.einsum('bkn,bn->bk', A, A[b, j]); io = i / (n + n[b, j][:, None] - i).clamp_min(1e-6); u = torch.where(io >= overlap, torch.full_like(u, -2e4), u); u[b, j] = -2e4
        return torch.stack(out), v


    @torch.no_grad()
    def gains(s, v, ks, zo, m, mix=True):
        """m times (look, stop), see several()"""
        B, L, K = v.shape; q = torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)); g = torch.arange(B, device=dev); p, Lam = belief(q, ks); dup = torch.diff(ks, dim=1, prepend=torch.zeros_like(ks[:, :1])) <= 0; l = q.amax(2).argmax(1); k = q.reshape(B, -1).argmax(1) % K; out = [(l, k)]
        if not mix:
            have = Lam[l][g, k]; dead = dup[l] | (v[g, l] < -1e3)
            for _ in range(m - 1): k = next_answer(p[g, l], Lam[l], have, dead); have = torch.maximum(have, Lam[l][g, k]); out.append((l, k))
            return out
        a = (ks.double() / zo[:, None].double() ** 2).reshape(-1); La = (torch.minimum(a[:, None], a[None]) / torch.maximum(a[:, None], a[None])).float()[None].expand(B, -1, -1); P = p.reshape(B, -1) / (v > -1e3).any(2).sum(1, keepdim=True).clamp_min(1); dead = (dup[None] | (v < -1e3)).reshape(B, -1); j = l * K + k; dead[g, j] = True; have = La[g, j]; near = (a.log()[:, None] - a.log()[None]).abs() < .12
        for _ in range(m - 1):
            j = next_answer(P, La, have, dead); j = (q.reshape(B, -1).masked_fill(dead | ~near[j], -1)).argmax(1)                              # of the stops of all looks with about this size, the one with the highest value
            have = torch.maximum(have, La[g, j]); dead = dead.clone(); dead[g, j] = True; out.append((j // K, j % K))
        return out

    @torch.no_grad()
    def best_set(s, st, size, m=3, token=False, anylook=False):
        """the m answers with the highest expected best IoU under the belief of the trusted look (m = 1: the best stop) -> m x B x h x w, by value"""
        rd = s.read(st); v, ks, zo = s.values(st, rd); q = torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)); B, L, K = v.shape; p, Lam = belief(q, ks); l = q.amax(2).argmax(1); g = torch.arange(B, device=dev); k = plan(p[g, l], Lam[l], m); u = q[g, l].gather(1, k); o = u.argsort(1, descending=True); k = k.gather(1, o); out = []; a = ks.float().log() - 2 * zo[:, None].log()
        for i in range(m):
            l2, k2 = l, k[:, i]
            if anylook: near = (a[None] - a[l, k2][:, None, None]).abs(); w = torch.where(near < .12, q, torch.full_like(q, -1)).reshape(B, -1); w[g, l * K + k2] += 1e-3; j = w.argmax(1); l2, k2 = j // K, j % K
            pot, W = s.pixels(st, rd, l2, k2, token); out.append(s.to_frame(pot, W, *size))
        return torch.stack(out), v


def batches(images, im, ps, zooms=ZO, bs=16):
    """objects grouped so that a batch shares its token grids and its frame size"""
    g = {}
    for j, i in enumerate(im): h, w = images[i].shape[:2]; g.setdefault((h, w), []).append(j)
    m = {}
    for (h, w), js in g.items(): m.setdefault((h, w), []).extend(js)
    return [np.array(js[a:a + bs]) for js in m.values() for a in range(0, len(js), bs)]


def frac(c, shape): return ((c[1] + .5) / shape[1], (c[0] + .5) / shape[0], c[2])


def interact(m, images, masks, n=20, bs=12, stop=None, token=False, verbose=True, seen=None):
    """The public click simulation. masks: H x W int8 (1 object, 0 rest, -1 ignored), one per image entry -> IoU after 1..n clicks"""
    N = len(images); out = np.zeros((N, n), np.float32); t0 = time.time(); done = 0
    for js in batches(images, range(N), m.ps, bs=bs):
        ck = [sets5.Clicker(masks[j]) for j in js]; sh = masks[js[0]].shape; pred = [np.zeros(sh, bool)] * len(js); act = np.ones(len(js), bool)
        for k in range(n):
            new = [frac(c.next(p), sh) if a else None for c, p, a in zip(ck, pred, act)]
            if k == 0: st = m.start(images, js, [[c] for c in new])
            else: m.click(st, new)
            M = m.answer(st, sh, token=token, seen=seen)[0].cpu().numpy(); pred = [p if a else q for p, q, a in zip(M, pred, act)]; out[js, k] = [sets5.iou(p, masks[j]) for p, j in zip(pred, js)]
            if stop: act &= out[js, k] < stop
            if not act.any(): out[js, k:] = out[js, k:k + 1]; break
        done += len(js)
        if verbose and done // 100 != (done - len(js)) // 100: print(f'   {done}/{N} {time.time() - t0:.0f}s', flush=True)
    return out


def report(c, name=''):
    """c: N x n curve -> the usual numbers"""
    f = lambda t: np.mean([sets5.noc(q, t) for q in c]); return f'{name:10s} N {len(c)} IoU@1 {100 * c[:, 0].mean():.1f} @2 {100 * c[:, 1].mean():.1f} @3 {100 * c[:, 2].mean():.1f} @5 {100 * c[:, min(4, c.shape[1] - 1)].mean():.1f} @{c.shape[1]} {100 * c[:, -1].mean():.1f} | NoC80 {f(.8):.2f} NoC85 {f(.85):.2f} NoC90 {f(.9):.2f}'
