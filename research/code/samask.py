"""The decision rules of the paper on the masks of another system: SAM ViT-B, official weights, nothing trained. SAM gives four masks for a click (three for an ambiguous click, one single), each with its predicted IoU.
Belief: q = L p, L the IoU between the masks themselves, p >= 0 with sum at most 1 (least squares). Question: the pixels on which the masks disagree fall into cells (the same masks contain them); asked is the cell with the highest
expected IoU after the reply, at the middle of its largest circle. The reply only updates the belief (no network run), or it goes back to SAM as a positive or negative click.
usage: samask.py S SET [part nparts]     SET: davis_train spelke_dev coco_dev cocopan_dev motion_dev pin_train fbms_train | sealed sets with SEALED=open        env MAX N=3 EPS=.1 RES TAG
ways (belief only): cut = ours, half = the cell that splits the belief most evenly, random = a random pixel on which the masks disagree; (reply as a click): the same three, and edge = the pixel with the least certain logit of the
answer, anyrandom = a random pixel within the box of the union; user = the usual simulated user, who sees the answer and clicks the middle of its largest error. set: the best of SAM's three and four masks."""
import sys, os, time; S, st = sys.argv[1:3]; part, np_ = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); N, EPS = int(os.environ.get('N', 3)), float(os.environ.get('EPS', .1))
import numpy as np, torch, cv2, engine9 as e9, sets5, sam_one; from scipy.optimize import nnls; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.08'))); t0 = time.time(); DEVS = ('davis_train', 'spelke_dev', 'coco_dev'); MORE = ('cocopan_dev', 'pin_train', 'fbms_train', 'motion_dev'); assert st in DEVS + MORE or os.environ.get('SEALED') == 'open', 'sealed set'
inner = lambda m_: e9.frac(sets5.Clicker(m_).next(np.zeros(m_.shape, bool)), m_.shape)


def objects():
    """-> images, image of every object, masks (1 object, 0 rest, -1 ignored), clicks (x, y, 1) as fractions, group: the same objects and clicks as in score9.py and ask9.py"""
    if st in DEVS: import looks; I, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(3).permutation(len(im))[:mx]); im = np.asarray(im)[sel]; return I, im, [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel], [(float(cen[j][0]), float(cen[j][1]), 1) for j in sel], im
    if st == 'spelke': import official; D = official.load(S, 'test'); D = [D[i] for i in np.sort(np.random.default_rng(3).permutation(len(D))[:mx])]; im = np.concatenate([[k] * len(d[2]) for k, d in enumerate(D)]); return [d[1] for d in D], im, [m_.astype(np.int8) for d in D for m_ in d[2]], [((float(np.clip(round(c[0]), 0, 255)) + .5) / 256, (float(np.clip(round(c[1]), 0, 255)) + .5) / 256, 1) for d in D for c in d[3]], im
    if st.startswith('motion'): import motset; I, im, M, cen, grp = motset.load(S, st.split('_')[1], mx=mx); return I, im, M, [(float(c[0]), float(c[1]), 1) for c in cen], grp
    if st.startswith('fbms'): import fbms; L = []; I, M, K, C = fbms.load('Trainingset' if st.endswith('train') else 'Testset', 3, L); im, grp = K[:, 0], C
    elif st.startswith('pin'): import pin; I, im, M, _, grp = pin.load(st.split('_')[1], mx)
    elif st.startswith('cocopan'): import cocopan; I, im, M, _, grp = cocopan.load(S, min(mx, 5000), use_dev=st.endswith('dev'))
    else: I, M, _ = sets5.load(st, mx); im = np.arange(len(I)); grp = im
    return I, im, M, [inner(m_) for m_ in M], grp


@torch.no_grad()
def run4(o):
    """all four masks (logits) and predicted IoU, the answer first: for one click the best of the three by predicted IoU, for several clicks the single mask, as SAM is meant to be used"""
    if o['out'] is None:
        e, size, sh = o['e']; xy = torch.as_tensor(sam.tf.apply_coords(np.array([[x * sh[1] - .5, y * sh[0] - .5] for x, y, _ in o['c']]), sh), dtype=torch.float, device='cuda')[None]; lab = torch.tensor([[int(bool(c[2])) for c in o['c']]], device='cuda'); one = len(o['c']) == 1
        sp, de = sam.net.prompt_encoder(points=(xy, lab), boxes=None, masks=None if one else o['low'][None, None]); lo, q = sam.net.mask_decoder.predict_masks(image_embeddings=e[None], image_pe=sam.net.prompt_encoder.get_dense_pe(), sparse_prompt_embeddings=sp, dense_prompt_embeddings=de); i = (1 + q[0, 1:].argsort(descending=True)).tolist(); i = i + [0] if one else [0] + i; o['out'] = lo[0][i], q[0][i]
    return o['out']


class Family:
    """SAM's masks for the clicks so far, at a quarter of SAM's resolution, and the belief over them"""
    def __init__(s, o):
        lo, q = run4(o); s.o = o; s.h, s.w = (int(np.ceil(v / 4)) for v in o['e'][1]); s.size = o['e'][1]; L = lo[:, :s.h, :s.w].cpu().numpy(); s.logit = L[0]; s.A = L > 0; s.q = q.cpu().numpy().clip(0, 1); a = s.A.reshape(len(s.A), -1).astype(np.float32); i = a @ a.T; n = a.sum(1); s.L = np.where(i > 0, i / np.maximum(n[:, None] + n[None] - i, 1), np.eye(len(a))); p = nnls(s.L, s.q)[0]; s.p = p / max(1., p.sum()); s.one = False

    def values(s, p): return s.L @ p

    def cells(s):
        """-> code of every pixel (which masks contain it), the codes on which the masks disagree"""
        c = (s.A * (1 << np.arange(len(s.A)))[:, None, None]).sum(0); u, n = np.unique(c, return_counts=True); full = (1 << len(s.A)) - 1; return c, [(int(v), int(k)) for v, k in zip(u, n) if 0 < v < full and k >= 4]

    def has(s, code): return (code >> np.arange(len(s.A)) & 1).astype(bool)

    def gain(s, code):
        i = s.has(code); y = np.where(i, 1 - EPS, EPS); return s.values(s.p * y).max() + s.values(s.p * (1 - y)).max() - s.values(s.p).max()

    def point(s, m):
        """middle of the largest circle inside the region m, as a fraction of the picture"""
        d = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; r, c = np.unravel_index(int(d.argmax()), d.shape); return s.at(r, c)

    def at(s, r, c): return (float(min((c + .5) * 4 / s.size[1], .9999)), float(min((r + .5) * 4 / s.size[0], .9999)))

    def ask(s, rule):
        """-> point, believed chance of yes, expected gain, membership of the masks; None if the masks agree everywhere"""
        c, U = s.cells()
        if rule == 'edge': r_, c_ = np.unravel_index(int(np.abs(s.logit).argmin()), s.logit.shape); code = int(c[r_, c_]); return s.at(r_, c_), code
        if rule == 'anyrandom':
            r_, c_ = np.nonzero(c); r_, c_ = rng.integers(r_.min(), r_.max() + 1), rng.integers(c_.min(), c_.max() + 1); return s.at(r_, c_), int(c[r_, c_])
        if not U: return None
        if rule == 'random': r_, c_ = np.nonzero((c > 0) & (c < (1 << len(s.A)) - 1)); k = rng.integers(len(r_)); return s.at(r_[k], c_[k]), int(c[r_[k], c_[k]])
        z = s.p / max(s.p.sum(), 1e-9); score = [s.gain(v) if rule == 'cut' else -abs(z[s.has(v)].sum() - .5) for v, _ in U]; v = U[int(np.argmax(score))][0]; return s.point(c == v), v


def mask(f, k, size):
    """SAM's own two steps (four times larger, cut to the picture, to the size of the truth) in one bilinear step"""
    h, w = f.o['e'][1]; a, b = h / size[0] / 4, w / size[1] / 4; return cv2.warpAffine(run4(f.o)[0][k].cpu().numpy(), np.array([[b, 0, .5 * b - .5], [0, a, .5 * a - .5]]), (size[1], size[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > 0


I, im, M, C, grp = objects(); mine = np.arange(len(M))[part::np_]; sam = sam_one.SamModel(); sam.net.image_encoder = sam.net.image_encoder if os.environ.get('ENCODE') else type('Gone', (torch.nn.Module,), dict(img_size=1024))()                # the embeddings are on disk
rng = np.random.default_rng(part); BEL, CLK = ('cut', 'half', 'random'), tuple(os.environ.get('CLK', 'cut,half,random,edge,user').split(',')); R = {f'{a}{"" if k else ".belief"}': np.zeros((len(mine), N + 1), np.float32) for k, W in ((0, BEL), (1, CLK)) for a in W}; X = np.zeros((len(mine), 12), np.float32)
new = lambda j, cl, low=None: dict(e=E, c=list(cl), low=low, out=None)
for i, j in enumerate(mine):
    E = sam.embed(I[im[j]]); ms = M[j].shape; o = new(j, [C[j]]); f0 = Family(o); truth = lambda xy: M[j][min(int(xy[1] * ms[0]), ms[0] - 1), min(int(xy[0] * ms[1]), ms[1] - 1)] == 1; u = np.array([sets5.iou(mask(f0, k, ms), M[j]) for k in range(len(f0.A))]); b = int(f0.values(f0.p).argmax()); n = f0.A.reshape(len(f0.A), -1).sum(1); nest = [(f0.A[a] & f0.A[c]).sum() / max(1, min(n[a], n[c])) for a, c in ((0, 1), (0, 2), (1, 2))]
    X[i, :8] = [u[0], u[b], u[:3].max(), u.max(), f0.q[0], f0.values(f0.p)[b], f0.p.sum(), np.mean(np.array(nest) > .9)]
    for w in BEL:                                                                                                        # the belief alone, SAM's masks stay as they are
        f = Family(o); r = R[w + '.belief'][i]; r[0] = u[0]; asked = set()
        for k in range(N):
            a = f.ask(w)
            if a is not None: y = truth(a[0]); z = f.has(a[1]); f.p = f.p * np.where(z == y, 1 - EPS, EPS); f.p = f.p / max(f.p.sum(), 1e-9) * min(1., X[i, 6])
            r[k + 1] = u[int(f.values(f.p).argmax())] if a is not None or k else r[0]
    for w in CLK:                                                                                                        # the reply is a click for SAM
        r = R[w][i]; r[0] = u[0]; q = new(j, [C[j]]); ck = sets5.Clicker(M[j]) if w == 'user' else None; cur = mask(f0, 0, ms)
        if ck: ck.next(np.zeros(ms, bool))
        for k in range(N):
            f = Family(q)
            if w == 'user': c_ = e9.frac(ck.next(cur), ms)
            else: a = f.ask(w); c_ = None if a is None else (*a[0], int(truth(a[0])))
            if c_ is None: r[k + 1] = r[k]; continue
            if w == 'cut' and k == 0: X[i, 8:11] = [f.p[f.has(a[1])].sum() / max(f.p.sum(), 1e-9), c_[2], f.gain(a[1])]
            q = new(j, q['c'] + [c_], low=run4(q)[0][0]); f = Family(q); cur = mask(f, 0, ms); r[k + 1] = sets5.iou(cur, M[j])
    if i % 100 == 99: print(f'   {i + 1}/{len(mine)} {time.time() - t0:.0f}s', flush=True)
tag = os.environ.get('TAG', 'sam_b'); gr = np.asarray(grp)[mine]; np.savez(f'{OUT}/samask_{st}_{tag}_p{part}.npz', **R, X=X, group=gr, idx=mine); x = X.mean(0)
if os.environ.get('CHECK'): print('one step against two: pixels that differ', np.mean([(mask(f, k, M[j].shape) != sam.up(run4(f.o)[0][k:k + 1], f.o, M[j].shape)[0].cpu().numpy()).mean() for k in range(4)]))
print(f'{st} {tag} {len(mine)} objects | first {100 * x[0]:.1f}, by the belief {100 * x[1]:.1f}, best of 3 {100 * x[2]:.1f}, of 4 {100 * x[3]:.1f}, predicted {100 * x[4]:.1f} | nested pairs {100 * x[7]:.0f} % | yes {x[8]:.2f}, true {x[9]:.2f}, gain expected {100 * x[10]:.1f} | ' + ' | '.join(f'{w} ' + ' '.join(f'{v:.1f}' for v in 100 * r.mean(0)) for w, r in R.items()) + f' | {time.time() - t0:.0f}s', flush=True)
