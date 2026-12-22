"""The same as pick9.py (its functions are imported from the frozen copy), spread over several processes.   pick9_par.py FROZEN DIRS OUTDIR CHAIN_TAGS SET MODELS CORES      (CORES: 1,2,3)"""
import sys, os, time; K, DIRS, OUT, tags, st, models, cores = sys.argv[1:8]; cores = [int(c) for c in cores.split(',')]; os.environ['THREADS'] = '1'; sys.path.insert(0, K); sys.argv = [sys.argv[0], DIRS, tags.split(',')[0], st]
import numpy as np, torch, pick9, multiprocessing as mp, itertools; assert os.path.dirname(pick9.__file__) == K; torch.set_num_threads(1); t0 = time.time(); G = {}


def one(a):
    tag, model, f, i = a; F = G[model][f]; d = G[tag][int(F['idx'][i])]; assert np.allclose(d['click'], F['click'][i]); return (int(F['idx'][i]), *pick9.value(d, F['B'][i], F['H'][i]))


def pin(q): os.sched_setaffinity(0, {q.get()})


if __name__ == '__main__':
    todo = [(t, m) for t in tags.split(',') for m in models.split(',') if not os.path.exists(f'{OUT}/value_{st}_{m}_{t}.npz') and pick9.files(f'prop_{st}_{m}') and pick9.files(f'chain_{st}_{t}')]
    for m in {m for _, m in todo}: G[m] = pick9.load(f'prop_{st}_{m}', ('B', 'H', 'idx', 'click'))
    for t in {t for t, _ in todo}: G[t] = pick9.chains(st, t)
    print(f'{st}: {len(todo)} files to make, loaded in {time.time() - t0:.0f}s', flush=True); c = mp.get_context('fork'); q = c.Queue(); [q.put(x) for x in cores]
    with c.Pool(len(cores), pin, (q,)) as p:
        for t, m in todo:
            o = sorted(p.imap_unordered(one, [(t, m, f, i) for f, F in enumerate(G[m]) for i in range(len(F['idx']))], chunksize=8), key=lambda r: r[0]); np.savez(f'{OUT}/value_{st}_{m}_{t}.npz', idx=np.array([r[0] for r in o]), **{k: np.array([r[j + 1] for r in o], np.float32) for j, k in enumerate('VWJ')}); print(f'{st} {m} {t}: {len(o)} pokes, {time.time() - t0:.0f}s', flush=True)
