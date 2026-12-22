"""Standard sets for click segmentation, read exactly as the public evaluation code reads them (SimpleClick v1.0 / RITM).
load(name) -> images (list of H x W x 3 uint8 RGB), masks (list of H x W int8: 1 object, 0 background, -1 ignored), names"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import os, glob, numpy as np, cv2
D = BIG + '/dl'


def dist(m):
    """exact L2 distance as in the public code, but without IPP: there the last bit depends on the memory address of the array and another pixel can win a tie"""
    on = cv2.ipp.useIPP(); cv2.ipp.setUseIPP(False); d = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 0)[1:-1, 1:-1]; cv2.ipp.setUseIPP(on); return d


def check(I, M): assert all(i.shape[:2] == m.shape and (m == 1).any() for i, m in zip(I, M)), 'picture and mask of different size, or an empty mask'


def rgb(f): return cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)


def load(name, mx=None, seed=0):
    I, M, N = [], [], []
    if name in ('grabcut', 'berkeley', 'davis345'):
        r, a, b = {'grabcut': ('grabcut/x/GrabCut', 'data_GT', 'boundary_GT'), 'berkeley': ('berkeley/x/Berkeley', 'images', 'masks'), 'davis345': ('davis345/x/DAVIS345', 'img', 'gt')}[name]
        ms = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(f'{D}/{r}/{b}/*.*')}
        for f in sorted(glob.glob(f'{D}/{r}/{a}/*.*'), key=os.path.basename):
            n = os.path.basename(f).split('.')[0]; m = cv2.imread(ms[n]).astype(np.int32); I.append(rgb(f)); N.append(n)
            if name == 'davis345': m = (m.max(2) > 0).astype(np.int8)
            else: v = m[:, :, 0]; m = np.where(v == 128, -1, np.where(v > 128, 1, v)).astype(np.int8)
            M.append(m)
    elif name in ('sbd', 'sbd_train'):                                                          # sbd_train: only to rehearse the code
        from scipy.io import loadmat; r = f'{D}/sbd/x/benchmark_RELEASE/dataset'; ids = [x.strip() for x in open(f"{r}/{'train' if name.endswith('train') else 'val'}.txt")]; ids = ids[:300] if name.endswith('train') else ids
        for i in ids:
            g = loadmat(f'{r}/inst/{i}.mat')['GTinst'][0][0][0].astype(np.int32)
            for k in np.unique(g):
                if k: N.append((i, int(k)))
        if mx and mx < len(N): N = [N[j] for j in np.sort(np.random.default_rng(seed).permutation(len(N))[:mx])]
        c = {}
        for i, k in N:
            if i not in c: c = {i: (rgb(f'{r}/img/{i}.jpg'), loadmat(f'{r}/inst/{i}.mat')['GTinst'][0][0][0].astype(np.int32))}
            I.append(c[i][0]); M.append((c[i][1] == k).astype(np.int8))
        check(I, M); return I, M, N
    else: raise ValueError(name)
    if mx and mx < len(N): j = np.sort(np.random.default_rng(seed).permutation(len(N))[:mx]); I, M, N = [I[q] for q in j], [M[q] for q in j], [N[q] for q in j]
    check(I, M); return I, M, N


class Clicker:
    """The click simulator of the public evaluation code: the next click is the innermost pixel of the larger error (by L2 distance to its border)."""
    def __init__(s, gt): s.g, s.keep, s.free = gt == 1, gt != -1, np.ones(gt.shape, bool); s.clicks = []

    def next(s, pred):
        fn, fp = s.g & ~pred & s.keep, ~s.g & pred & s.keep; dt = lambda m: dist(m) * s.free; a, b = dt(fn), dt(fp); pos = a.max() > b.max(); d = a if pos else b; y, x = np.unravel_index(int(d.argmax()), d.shape); s.free[y, x] = False; s.clicks.append((int(y), int(x), bool(pos))); return s.clicks[-1]


def iou(p, g): k = g != -1; t = g == 1; return float((p & t & k).sum() / max(((p | t) & k).sum(), 1))


def noc(curve, t, mx=20):
    """clicks needed to reach IoU t, at most mx"""
    k = np.flatnonzero(np.asarray(curve[:mx]) >= t); return int(k[0]) + 1 if len(k) else mx


def first_clicks(M): return np.array([[(c[1] + .5) / m.shape[1], (c[0] + .5) / m.shape[0]] for m in M for c in [Clicker(m).next(np.zeros(m.shape, bool))]])
