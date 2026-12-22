"""LIGH over many seeds of the locked recipe, from the chain files of the frozen code (sealpick.py multi), all seeds scored the same way.
SpelkeBench: official AR and mIoU per image (official.py; the chain of seed 0 gives exactly the numbers of the main pipeline); FBMS and held-out motion: IoU of the one answer, clips weighted equally;
DAVIS-345: IoU per poke. Per seed, mean, standard deviation, range; 95 % interval over seeds and images together (both resampled, 4,000 draws; FBMS, held-out motion and DAVIS-345: clips); how many seeds reach the published 54.1 AR of SpelkeNet 7B and 52.5 of PSI 1B.
usage: seeds10.py S DIR OUT.json SEEDS [PROCESSES]        DIR: sealed/pick; SEEDS like 0,1,2,3"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, json, glob, numpy as np; from multiprocessing import Pool
S, d, out = sys.argv[1:4]; SEEDS = [int(s) for s in sys.argv[4].split(',')]; NP = int(sys.argv[5]) if len(sys.argv) > 5 else 5; sys.path.insert(0, HERE); import official as of
def chain(st, s, keys):
    f = sorted(glob.glob(f'{d}/chain_{st}_final_s{s}_p*.npz')); assert f, (st, s); Z = [np.load(x, allow_pickle=True) for x in f]; z = {k: np.concatenate([q[k] for q in Z]) for k in dict.fromkeys(('idx',) + tuple(keys))}; o = z['idx'].argsort(); assert len(np.unique(z['idx'])) == len(o), (st, s, 'parts overlap'); return {k: z[k][o] for k in keys}
G = None
def spelke(s):
    global G
    if G is None: G = [x[2] for x in of.load(S, 'all')]
    c = chain('spelke_all', s, ('T', 'im')); return np.array([of.scores(np.unpackbits(c['T'][c['im'] == j], axis=-1).astype(bool), G[j])[0][:2] for j in range(len(G))])
MATCH = S + '/r5/rev/evalcode/davis345_match.npz'
def other(s):
    """per set: the pokes, and per clip the sum of what counts and its weight (FBMS, held-out motion: the clip's mean IoU, weight 1; DAVIS-345: the sum of IoU over its pokes, weight their number)"""
    r = {}
    for st in ('fbms_test', 'motion_test', 'davis345'):
        c = chain(st, s, ('U', 'group', 'idx')); g = c['group'].astype(str) if st != 'davis345' else np.load(MATCH)['clip'].astype(str)[c['idx']]; u, i, n = np.unique(g, return_inverse=True, return_counts=True); x = 100 * c['U'].astype(float)
        r[st] = (c['idx'], np.bincount(i, x) / n, np.ones(len(u))) if st != 'davis345' else (c['idx'], np.bincount(i, x), n.astype(float))
    return r
if __name__ == '__main__':
    with Pool(NP) as p: SP = p.map(spelke, SEEDS); OT = p.map(other, SEEDS)
    A = 100 * np.stack(SP); rng = np.random.default_rng(0); n, m = len(SEEDS), A.shape[1]; J = dict(seeds=SEEDS, spelke={}, other={})
    for y, name in enumerate(('ar', 'miou')):
        v = A[:, :, y].mean(1); bs = np.array([A[rng.integers(n, size=n)][:, rng.integers(m, size=m), y].mean() for _ in range(4000)])
        J['spelke'][name] = dict(per_seed=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)) if n > 1 else 0., min=float(v.min()), max=float(v.max()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    J['spelke']['ar']['reach_54.1'] = int((A[:, :, 0].mean(1) >= 54.1).sum()); J['spelke']['ar']['reach_52.5'] = int((A[:, :, 0].mean(1) >= 52.5).sum())
    for st in OT[0]:
        assert all(np.array_equal(o[st][0], OT[0][st][0]) for o in OT), (st, 'pokes differ between seeds')
        P, Q = np.stack([o[st][1] for o in OT]), OT[0][st][2]; v = P.sum(1) / Q.sum(); G_ = len(Q); bs = np.array([(P[rng.integers(n, size=n)][:, k].sum(1) / Q[k].sum()).mean() for k in rng.integers(G_, size=(4000, G_))])
        J['other'][st] = dict(per_seed=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)) if n > 1 else 0., min=float(v.min()), max=float(v.max()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), clips=G_)
    json.dump(J, open(out, 'w'), indent=1)
    for k, v in J['spelke'].items(): print(f'SpelkeBench {k}: ' + ' '.join(f'{x:.1f}' for x in v['per_seed']) + f" | mean {v['mean']:.2f} sd {v['sd']:.2f} [{v['lo']:.1f}, {v['hi']:.1f}]" + (f" | seeds >= 54.1: {v['reach_54.1']}, >= 52.5: {v['reach_52.5']}" if k == 'ar' else ''))
    for k, v in J['other'].items(): print(f'{k}: ' + ' '.join(f'{x:.1f}' for x in v['per_seed']) + f" | mean {v['mean']:.2f} sd {v['sd']:.2f} [{v['lo']:.1f}, {v['hi']:.1f}]")
