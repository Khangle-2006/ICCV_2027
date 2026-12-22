"""LIGH's belief with SAM's masks: SAM ViT-B proposes masks for the click, the belief learned from video chooses among them and chooses the question; the reply cuts the belief and goes back to SAM as a click.
V(A) = sum over looks l and stops k of p_lk IoU(A, region k of look l). Question about point j: gain = max_A sum_lk p_lk y_lk IoU + max_A sum_lk p_lk (1 - y_lk) IoU - max_A V(A), y_lk = 1 - eps if region k of look l holds j, else eps. Points asked: the middle of the largest
circle of every cell in which the same masks agree (as in samask.py).
usage: samlig.py S READER STAGE2 SET [part nparts]      env MAX N=3 EPS=.1 FRAC RES TAG BS WAYS=cut,half,random,user SEALED=open
stored per object and way: IoU after 0..N replies, (i) belief only: SAM's first masks stay, (ii) new: SAM's mask for all clicks so far, (iii) pool: the mask with the largest V among all masks so far; F: the first answers (SAM's own choice, LIGH's choice among 3, among 4, by LIGH's answer, LIGH alone, best of 3, smallest, middle, largest),
Y: believed chance of yes, reply, expected gain"""
import sys, os, time; S, rd_, s2, st = sys.argv[1:5]; part, np_ = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); N, EPS = int(os.environ.get('N', 3)), float(os.environ.get('EPS', .1)); WAYS = os.environ.get('WAYS', 'cut,half,random,user').split(','); sys.argv = [sys.argv[0], S, st]
import numpy as np, torch, cv2, engine9 as e9, sets5, clicksets, sam_one; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.25'))); t0 = time.time(); I, im, M, C, grp = clicksets.load(S, st, mx); im = np.asarray(im); mine = np.arange(len(M))[part::np_]; m = e9.Model(S, rd_, s2); sam = sam_one.SamModel(); sam.net.image_encoder = sam.net.image_encoder if os.environ.get('ENCODE') else type('Gone', (torch.nn.Module,), dict(img_size=1024))(); K = 56


@torch.no_grad()
def masks(img, clicks, low=None):
    """SAM's masks as logits: one click: the three of an ambiguous click by predicted IoU, then the single one; several clicks: the single one, with the last mask as a prompt, as SAM is meant to be used"""
    e, size, sh = sam.embed(img); xy = torch.as_tensor(sam.tf.apply_coords(np.array([[x * sh[1] - .5, y * sh[0] - .5] for x, y, _ in clicks]), sh), dtype=torch.float, device='cuda')[None]; lab = torch.tensor([[int(bool(c[2])) for c in clicks]], device='cuda'); one = len(clicks) == 1
    sp, de = sam.net.prompt_encoder(points=(xy, lab), boxes=None, masks=None if one else low[None, None]); lo, q = sam.net.mask_decoder.predict_masks(image_embeddings=e[None], image_pe=sam.net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de); i = (1 + q[0, 1:].argsort(descending=True)).tolist() + [0] if one else [0]; return lo[0][i], q[0][i], size


def big(lo, size, ms): a, b = size[0] / ms[0] / 4, size[1] / ms[1] / 4; return cv2.warpAffine(lo.cpu().numpy(), np.array([[b, 0, .5 * b - .5], [0, a, .5 * a - .5]]), (ms[1], ms[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > 0


@torch.no_grad()
def on_tokens(A, size, win, th, tw, ps):
    """share of every token of a look that the mask covers, and the area of the whole mask in tokens of this look"""
    h, w = size[0] / 4, size[1] / 4; r = torch.arange(256, device=A.device) + .5; B = (A > 0).double() * (r < h)[:, None] * (r < w); J = torch.nn.functional.pad(B.cumsum(1).cumsum(2), (1, 0, 1, 0)); y, x, H, W = (float(v) for v in win[:4]); ry, rx = ((torch.arange(th + 1, device=A.device, dtype=torch.double) * ps + y) / H * h).clamp(0, 256), ((torch.arange(tw + 1, device=A.device, dtype=torch.double) * ps + x) / W * w).clamp(0, 256)
    def at(J, r, d): i = r.floor().long().clamp(max=255); f = (r - i).reshape([-1 if k == d else 1 for k in range(3)]); return J.index_select(d, i) * (1 - f) + J.index_select(d, i + 1) * f
    k = at(at(J, ry, 1), rx, 2); s = k[:, 1:, 1:] - k[:, :-1, 1:] - k[:, 1:, :-1] + k[:, :-1, :-1]; unit = (h / H * ps) * (w / W * ps); return (s / unit).clamp(0, 1).reshape(len(A), -1).float(), (B.sum((1, 2)) / unit).float()


class Chains:
    """the nested regions of all looks of one object and the belief over them"""
    def __init__(s, st_, rd, p, b): s.L = [(L['w'][b].tolist(), L['th'], L['tw'], r['shell'][b].long().reshape(-1)) for L, r in zip(st_['L'], rd)]; s.p = (p[b] / p[b].sum().clamp_min(1e-9)).float()

    def iou(s, lo, size):
        """n masks -> IoU with every region: n x L x K"""
        o = []
        for w, th, tw, sh in s.L: x, area = on_tokens(lo, size, w, th, tw, m.ps); k = sh.clamp(0, K); c = torch.zeros(len(lo), K + 1, device='cuda').index_add_(1, k, x)[:, :K].cumsum(1); n = torch.zeros(K + 1, device='cuda').index_add_(0, k, torch.ones_like(x[0]))[:K].cumsum(0); o.append(c / (n[None] + area[:, None] - c).clamp_min(1e-6))
        return torch.stack(o, 1)

    def holds(s, xy):
        """which regions hold the point: L x K (a look that does not show it: none)"""
        o = torch.zeros(len(s.L), K, device='cuda')
        for l, (w, th, tw, sh) in enumerate(s.L):
            r, c = int(np.floor((xy[1] * w[2] - w[0]) / m.ps)), int(np.floor((xy[0] * w[3] - w[1]) / m.ps))
            if 0 <= r < th and 0 <= c < tw: o[l] = (torch.arange(K, device='cuda') >= sh[r * tw + c]).float()
        return o


def cells(A):
    """A: n x h x w boolean -> list of (point as row, column; number of pixels) for every cell on which the masks disagree"""
    c = (A * (1 << np.arange(len(A)))[:, None, None]).sum(0); u, n = np.unique(c, return_counts=True); full = (1 << len(A)) - 1; o = []
    for v, k in zip(u, n):
        if 0 < v < full and k >= 4: d = cv2.distanceTransform(np.pad(c == v, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; o.append((np.unravel_index(int(d.argmax()), d.shape), int(k)))
    return c, o


R = {f'{w}.{k}': np.zeros((len(mine), N + 1), np.float32) for w in WAYS for k in ('belief', 'new', 'pool')}; F, Y = np.zeros((len(mine), 9), np.float32), np.full((len(mine), N, 3), -1, np.float32); rng = np.random.default_rng(part); pos = {j: i for i, j in enumerate(mine)}; g_ = {}; done = 0; BS = int(os.environ.get('BS', 8)); [g_.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j) for j in mine]
for (sh, ms), q in g_.items():
    for a in range(0, len(q), BS):
        js = q[a:a + BS]
        with torch.no_grad(): s = m.start(I, im[js], [[C[j]] for j in js]); T, o_ = m.answer(s, ms); T = T.cpu().numpy(); rd = m.read(s); v, ks, zo = m.values(s, rd); p, _ = e9.belief(torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)), ks)
        for b, j in enumerate(js):
            i = pos[j]; ch = Chains(s, rd, p, b); lo, pq, size = masks(I[im[j]], [C[j]]); h, w = int(np.ceil(size[0] / 4)), int(np.ceil(size[1] / 4)); U0 = ch.iou(lo, size); X = [big(x, size, ms) for x in lo]; u = [sets5.iou(x, M[j]) for x in X]; V = (U0 * ch.p).sum((1, 2)).cpu().numpy(); at = lambda r, c: (float(min((c + .5) * 4 / size[1], .9999)), float(min((r + .5) * 4 / size[0], .9999))); truth = lambda xy: M[j][min(int(xy[1] * ms[0]), ms[0] - 1), min(int(xy[0] * ms[1]), ms[1] - 1)] == 1
            J = [(x & T[b]).sum() / max(1, (x | T[b]).sum()) for x in X]; ar = np.argsort([x.sum() for x in X[:3]]); F[i] = [u[0], u[int(V[:3].argmax())], u[int(V.argmax())], u[int(np.argmax(J[:3]))], sets5.iou(T[b], M[j]), max(u[:3]), *[u[k] for k in ar]]
            for w_ in WAYS:
                P, pool, up, low = ch.p.clone(), lo.clone(), U0, None; ious = list(u); first = int(V.argmax()); cl = [C[j]]; cur = first; ans = X[first]; [R[f'{w_}.{k}'].__setitem__((i, 0), u[first]) for k in ('belief', 'new', 'pool')]; ck = sets5.Clicker(M[j]) if w_ == 'user' else None
                if ck: ck.next(np.zeros(ms, bool))
                for t in range(N):
                    if ck: xy = e9.frac(ck.next(ans), ms); yes = bool(xy[2]); xy = xy[:2]; hold = ch.holds(xy)
                    else:
                        A = (pool[:, :h, :w] > 0).cpu().numpy(); c, U = cells(A[-6:] if len(A) > 6 else A)
                        if not U: [R[f'{w_}.{k}'].__setitem__((i, t + 1), R[f'{w_}.{k}'][i, t]) for k in ('belief', 'new', 'pool')]; continue
                        if w_ == 'random': r_, c_ = np.nonzero((c > 0) & (c < c.max())) if False else np.nonzero(np.isin(c, [int(c[z]) for z, _ in U])); k = rng.integers(len(r_)); xy = at(r_[k], c_[k]); hold = ch.holds(xy)
                        else:
                            pts = [at(*z) for z, _ in U]; H = torch.stack([ch.holds(z) for z in pts]); W = (1 - EPS) * H + EPS * (1 - H); yes_ = torch.einsum('lk,nlk,mlk->mn', P, up, W).amax(1); no_ = torch.einsum('lk,nlk,mlk->mn', P, up, 1 - W).amax(1); now = (up * P).sum((1, 2)).max(); gain = yes_ + no_ - now; py = torch.einsum('lk,mlk->m', P, H) / P.sum(); k = int(gain.argmax()) if w_ == 'cut' else int((py - .5).abs().argmin()); xy, hold = pts[k], H[k]
                            if w_ == 'cut': Y[i, t] = [float(py[k]), 0, float(gain[k] / P.sum())]
                        yes = bool(truth(xy)); Y[i, t, 1] = yes if w_ == 'cut' else Y[i, t, 1]
                    P = P * torch.where((hold > .5) == yes, 1 - EPS, EPS); P = P / P.sum().clamp_min(1e-12); cl = cl + [(*xy, int(yes))]; R[f'{w_}.belief'][i, t + 1] = u[int((U0 * P).sum((1, 2)).argmax())]
                    n_, _, _ = masks(I[im[j]], cl, low=pool[cur] if low is None else low); low = n_[0]; pool = torch.cat([pool, n_]); up = torch.cat([up, ch.iou(n_, size)]); x = big(n_[0], size, ms); ious.append(sets5.iou(x, M[j])); R[f'{w_}.new'][i, t + 1] = ious[-1]; k = int((up * P).sum((1, 2)).argmax()); R[f'{w_}.pool'][i, t + 1] = ious[k]; ans = x
        done += len(js)
        if done // 100 != (done - len(js)) // 100: print(f'   {done}/{len(mine)} {time.time() - t0:.0f}s', flush=True)
tag = os.environ.get('TAG', s2); gr = np.asarray(grp)[mine]; np.savez(f'{OUT}/samlig_{st}_{tag}_p{part}.npz', **R, F=F, Y=Y, idx=mine, group=gr); f = lambda x: ' '.join(f'{v:.1f}' for v in 100 * x.mean(0)); print(f'{st} {tag} {len(mine)} objects | SAM {f(F[:, :1])}, LIGH chooses among 3 {f(F[:, 1:2])}, among 4 {f(F[:, 2:3])}, by its answer {f(F[:, 3:4])}, LIGH alone {f(F[:, 4:5])}, best of 3 {f(F[:, 5:6])}, smallest middle largest {f(F[:, 6:])} | ' + ' | '.join(f'{k} {f(v)}' for k, v in R.items()) + f' | yes {Y[:, 0, 0].mean():.2f} true {Y[:, 0, 1].mean():.2f} gain {100 * Y[:, 0, 2].mean():.1f} | {time.time() - t0:.0f}s', flush=True)
