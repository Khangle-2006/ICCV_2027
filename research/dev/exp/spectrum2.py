"""How much fine detail does one token see? Every image is shown as the network sees it at zoom 1 (longer side = 32 tokens of 16 pixels); energy per octave in cycles per token.
Then: down to which longer side must test images be reduced so that a token sees as little detail as in the training frames? No label is used."""
import sys, os; S = sys.argv[1]; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, cv2, looks; cv2.setNumThreads(4)
R = np.random.default_rng(0); r4 = S + '/r4/k400'; ext = '<LIGH_BIG>/data/r4/k400'; n = 256
def train(p, k): x = np.load(p + '_img.npy', mmap_mode='r'); ok = np.flatnonzero(np.load(p + '_meta.npz')['ok']); return [np.asarray(x[i]) for i in np.sort(R.choice(ok, k, replace=False))]
def seen(a, cap=0):
    h, w = a.shape[:2]; f = cap / max(h, w) if cap else 1
    if f < 1: a = cv2.resize(a, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    f = 512 / max(h, w); H, W = max(n, round(h * f)), max(n, round(w * f)); a = cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if a.shape[1] > W else cv2.INTER_CUBIC); y, x = (H - n) // 2, (W - n) // 2; return a[y:y + n, x:x + n]
fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij'); rad = np.hypot(fy, fx) * 16; wn = np.outer(np.hanning(n), np.hanning(n)); B = [(4, 8), (2, 4), (1, 2), (.5, 1), (.25, .5)]
def octaves(L):
    e = np.zeros((len(L), len(B)))
    for i, a in enumerate(L): g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(float); g = (g - g.mean()) * wn; P = np.abs(np.fft.fft2(g)) ** 2; e[i] = [P[(rad >= lo) & (rad < hi)].sum() for lo, hi in B]
    return np.log10((e + 1e-9) / (e.sum(1, keepdims=True) + 1e-9))
def stat(e): m = np.nanmedian(e, 0); return np.array([m[1], m[2], np.nanmedian(e[:, 1] - e[:, 3]), np.nanmedian(e[:, 2] - e[:, 3])])
names = ('share 2-4 c/token', 'share 1-2', '2-4 against .5-1', '1-2 against .5-1')
K = stat(octaves([seen(q) for i in range(6) for q in train(f'{r4}/p{i}', 80)])); C = stat(octaves([seen(q) for i in range(100, 104) for q in train(f'{ext}/c{i}', 100)])); print(' ' * 30, ' '.join(f'{q:>18s}' for q in names)); sh = lambda a, v: print(f'{a:30s}', ' '.join(f'{x:18.2f}' for x in v), flush=True); sh('Kinetics frames', K); sh('Charades frames', C)
caps = (256, 224, 208, 192, 176, 160, 144, 128, 112, 96)
for st in ('spelke_dev', 'coco_dev', 'davis_train'):
    I = looks.base(S, st)[0]; I = [np.asarray(x) for x in (I.values() if isinstance(I, dict) else I)]; I = [I[i] for i in np.sort(R.permutation(len(I))[:150])]; T = []; print(st, I[0].shape); sh('   full', stat(octaves([seen(a) for a in I])))
    for c in caps: v = stat(octaves([seen(a, c) for a in I])); T.append(v); sh(f'   longer side {c}', v)
    T = np.array(T); lc = np.log2(caps)
    for nm, t in (('Kinetics', K), ('Charades', C)): print(f'   equal to {nm}: longer side', ' '.join(f'{2 ** np.interp(t[k], T[::-1, k], lc[::-1]):18.0f}' for k in range(4)), flush=True)
