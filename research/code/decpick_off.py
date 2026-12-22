"""The mask decoder draws, LIGH stops (PREREG 21/12/2026, 00:59), on SpelkeBench with the official measure: AR and mIoU per image (official.py)
for every way of choosing among the decoder's twelve masks - its own predicted IoU (own), our V (eq. judge), V times Q, the mask nearest our answer (near),
the best of the twelve (best) - and for LIGH's own answer (ours, the chain files of the frozen code). Masks: F, the decoder's mask at the native 256 x 256.
Seeds averaged per image; 95 % intervals of the differences from 2,000 bootstrap samples of images (rng 0), as everywhere in the paper.
Check: the decoder's own choice must give the numbers of the main table (off_all_dec_s*), and ours those of off_all_final_s*.
usage: decpick_off.py S DIR OUT.json SEEDS          DIR: sealed/pick"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, glob, json, numpy as np; from multiprocessing import Pool
S, d, out = sys.argv[1:4]; SEEDS = sys.argv[4].split(','); sys.path.insert(0, HERE); import official as of
D = BIG
def npz(pat, keys):
    f = sorted(glob.glob(f'{d}/{pat}.npz')); assert f, pat; Z = [np.load(x, allow_pickle=True) for x in f]; z = {k: np.concatenate([q[k] for q in Z]) for k in ('idx',) + tuple(keys)}
    o = z['idx'].argsort(); assert len(np.unique(z['idx'])) == len(o), (pat, 'parts overlap'); return {k: z[k][o] for k in ('idx',) + tuple(keys)}
G = None
def seed(s):
    global G
    if G is None: G = [x[2] for x in of.load(S, 'all')]
    P = npz(f'prop_spelke_all_dec_s{s}_p*', ('F', 'Q', 'U', 'im')); V = npz(f'value_spelke_all_dec_s{s}_final_s{s}', ('V', 'J')); C = npz(f'chain_spelke_all_final_s{s}_p*', ('T', 'im'))
    assert np.array_equal(P['idx'], V['idx']) and np.array_equal(P['idx'], C['idx']) and np.array_equal(P['im'], C['im']), 'pokes differ'
    k = np.arange(len(P['idx'])); pick = dict(own=P['Q'].argmax(1), V=V['V'].argmax(1), VQ=(V['V'] * P['Q']).argmax(1), near=V['J'].argmax(1), best=P['U'].argmax(1))
    r = {a: np.array([of.scores(np.unpackbits(P['F'][k[P['im'] == j], i[P['im'] == j]], axis=-1).astype(bool), G[j])[0][:2] for j in range(len(G))]) for a, i in pick.items()}
    r['ours'] = np.array([of.scores(np.unpackbits(C['T'][C['im'] == j], axis=-1).astype(bool), G[j])[0][:2] for j in range(len(G))]); return r
if __name__ == '__main__':
    with Pool(len(SEEDS)) as p: R = p.map(seed, SEEDS)
    for s, r in zip(SEEDS, R):                                                                                          # the check against the main table
        for a, tag in (('own', f'dec_s{s}'), ('ours', f'final_s{s}')):
            f = sorted(glob.glob(f'{D}/sealed/off_all_{tag}_p*.npz')); A = np.concatenate([np.load(x)['A'] for x in f])[:, :2]
            print(f'seed {s} {a}: here {100 * r[a].mean(0).round(4)}, main table {100 * A.mean(0).round(4)}', 'SAME' if np.allclose(r[a].mean(0), A.mean(0), atol=2e-4) else ('within 0.1' if np.allclose(r[a].mean(0), A.mean(0), atol=1e-3) else 'DIFFERENT'))
    M = {a: 100 * np.mean([r[a] for r in R], 0) for a in R[0]}; n = len(R[0]['own']); rng = np.random.default_rng(0); b = rng.integers(n, size=(2000, n)); J = dict(seeds=SEEDS, n=n, mean={}, diff={})
    for a, v in M.items(): J['mean'][a] = v.mean(0).tolist()
    for a, c in (('V', 'own'), ('VQ', 'own'), ('V', 'ours'), ('VQ', 'ours'), ('own', 'ours'), ('near', 'own')):
        x = M[a] - M[c]; bs = x[b].mean(1); J['diff'][f'{a}-{c}'] = [[float(x[:, m].mean()), float(np.percentile(bs[:, m], 2.5)), float(np.percentile(bs[:, m], 97.5))] for m in (0, 1)]
    json.dump(J, open(out, 'w'), indent=1)
    print('SpelkeBench, official AR / mIoU, seeds', ','.join(SEEDS), ':', ' | '.join(f'{a} {v[0]:.1f} / {v[1]:.1f}' for a, v in J['mean'].items()))
    for k, v in J['diff'].items(): print(f'  {k}: AR {v[0][0]:+.1f} [{v[0][1]:+.1f}, {v[0][2]:+.1f}]  mIoU {v[1][0]:+.1f} [{v[1][1]:+.1f}, {v[1][2]:+.1f}]')
