"""How much fine detail do the training frames really hold, compared with the dev photographs? Share of the image energy in each octave (radial spectrum), frames of 256 x 256.
Then: down to which size must the photographs be reduced to have as little fine detail as the training frames? No label is used."""
import sys, os; S = sys.argv[1]; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, cv2, looks
R = np.random.default_rng(0); r4 = S + '/r4/k400'; ext = '<LIGH_BIG>/data/r4/k400'
def train(p, n=300): x = np.load(p + '_img.npy', mmap_mode='r'); ok = np.flatnonzero(np.load(p + '_meta.npz')['ok']); return [np.asarray(x[i]) for i in np.sort(R.choice(ok, n, replace=False))]
def sq(a, n=256, cap=0):
    h, w = a.shape[:2]; s = min(h, w); a = a[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
    if cap: a = cv2.resize(a, (cap, cap), interpolation=cv2.INTER_AREA) if s > cap else a
    return cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA if a.shape[0] > n else cv2.INTER_CUBIC)
fy, fx = np.meshgrid(np.fft.fftfreq(256), np.fft.fftfreq(256), indexing='ij'); rad = np.hypot(fy, fx); wn = np.outer(np.hanning(256), np.hanning(256)); B = [(1 / 2 ** (k + 1), 1 / 2 ** k) for k in range(1, 7)]
def octaves(L):
    e = np.zeros((len(L), len(B)))
    for i, a in enumerate(L): g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(float); g = (g - g.mean()) * wn; P = np.abs(np.fft.fft2(g)) ** 2; e[i] = [P[(rad >= lo) & (rad < hi)].sum() for lo, hi in B]
    return np.log10(e / e.sum(1, keepdims=True))
K = octaves([q for i in range(6) for q in train(f'{r4}/p{i}', 100)]); C = octaves([q for i in range(100, 104) for q in train(f'{ext}/c{i}', 100)]); print('octave (cycles per pixel)      ', '  '.join(f'{lo:.3f}-{hi:.3f}' for lo, hi in B)); sh = lambda n, e: print(f'{n:30s} ', '  '.join(f'{v:11.2f}' for v in np.nanmedian(e, 0)))
sh('Kinetics frames', K); sh('Charades frames', C); T = np.median(K, 0)[:2]
for st in ('spelke_dev', 'coco_dev', 'davis_train'):
    I = looks.base(S, st)[0]; I = [np.asarray(x) for x in (I.values() if isinstance(I, dict) else I)]; I = [I[i] for i in np.sort(R.permutation(len(I))[:200])]; print(st, I[0].shape)
    for cap in (0, 176): e = octaves([sq(a, cap=cap or 256) for a in I]); sh(f'   short side {cap or 256}', e)
