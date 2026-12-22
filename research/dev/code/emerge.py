"""Are the value curves that the released network predicts beliefs in disguise (q = K w with w >= 0), although nothing asked for it?
Controls: curves of a random network of the same shape (smooth noise with the same mean and spread), and the curves with stops shuffled in blocks."""
import sys, numpy as np; S = sys.argv[1]; from scipy.optimize import nnls; from multiprocessing import Pool
sys.path.insert(0, '<ROUND4>/research')


def fit(a): K, y = a; w, r = nnls(K, y); f = K @ w; return np.abs(f - y).mean(), y.max() - y[f.argmax()], w.sum(), int(f.argmax() == y.argmax()), (w > .02).sum(), f


if __name__ == '__main__':
    P = Pool(16); rng = np.random.default_rng(0)
    for st in ('spelke_dev', 'coco_dev', 'davis_train'):
        A = dict(np.load(f'{S}/r5/ans_{st}_s0.npz')); V = A['val']; wins = A['win']; I = rng.permutation(len(V))[:300]; jobs, R = [], []
        for i in I:
            for l in range(4):
                N = int(wins[i, l, 4] * wins[i, l, 5]); ks = np.unique(np.round(np.logspace(0, np.log10(.9 * N), 56)).astype(int)); ks = np.concatenate([ks, np.repeat(ks[-1:], 56 - len(ks))]).astype(float); u, ix = np.unique(ks, return_index=True); K = np.minimum(u[:, None], u[None]) / np.maximum(u[:, None], u[None]); y = V[i, l, ix].astype(float); z = np.convolve(rng.normal(size=len(u) + 8), np.ones(9) / 9, 'valid'); z = y.mean() + (z - z.mean()) / z.std() * y.std(); jobs += [(K, y), (K, np.clip(z, .01, .99))]
        r = P.map(fit, jobs, chunksize=64); g, c = r[0::2], r[1::2]; print(st, 'curves', len(g), '| network: mean abs error %.4f, same best stop %.3f, value lost %.4f, total mass %.3f, stops with mass > .02: %.1f' % (*[np.mean([x[k] for x in g]) for k in (0, 3, 1, 2, 4)],), '| smooth noise with the same mean and spread: error %.4f' % np.mean([x[0] for x in c]), '| spread of the curves %.3f' % np.mean([j[1].std() for j in jobs[0::2]]))
