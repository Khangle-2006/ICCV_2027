"""One click, two truths: PartImageNet has for every image a map of parts and a map of whole objects. The click is the middle of a part, and both the part and the whole object around it count as what may have been meant.
load(split, mx): mx random images, in each one random part that covers at least .5 % of the image, lies to 90 % in one whole object and differs from it (IoU below .75)
-> images, image of every object, masks, clicks (x, y) as fractions, group 'part/NAME' or 'whole/NAME'; objects 2k and 2k + 1 are the part and the whole of the same click.
usage: pinpairs.py S SPLIT MX ask READER STAGE2 N | one READER STAGE2 | sam           runs ask9.py, score9.py or samask.py on these clicks"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np


def load(split='train', mx=10 ** 9):
    import pin, sets5; I, im, M, _, G = pin.load(split, mx); kind = np.array([g.split('/')[0] for g in G]); name = np.array([g.split('/')[1] for g in G]); rng = np.random.default_rng(1); O = [], [], [], [], []
    for k in range(len(I)):
        js = np.flatnonzero(im == k); P, W, c = js[kind[js] == 'part'], js[kind[js] == 'whole'], []
        for p in P:
            a = M[p] == 1; n = a.sum()
            if n < .005 * a.size: continue
            for w in W:
                b = M[w] == 1; s = (a & b).sum()
                if s >= .9 * n and s / (n + b.sum() - s) < .75: c.append((p, w)); break
        if not c: continue
        p, w = c[rng.integers(len(c))]; y, x, _ = sets5.Clicker(M[p]).next(np.zeros(M[p].shape, bool)); sh = M[p].shape
        if M[w][y, x] != 1: continue
        for j, t in ((p, 'part'), (w, 'whole')): O[1].append(len(O[0])); O[2].append(M[j]); O[3].append(((x + .5) / sh[1], (y + .5) / sh[0])); O[4].append(f'{t}/{name[p]}')
        O[0].append(I[k])
    return O[0], np.array(O[1]), O[2], np.array(O[3]), np.array(O[4])


if __name__ == '__main__':
    import runpy; S, split, mx, what = sys.argv[1:5]; HERE = os.path.dirname(os.path.abspath(__file__)); assert split == 'train' or os.environ.get('SEALED') == 'open', 'sealed set'; os.environ['SEALED'] = 'open'; os.environ.setdefault('KK_ROOT', S + '/r3work')
    if what == 'look':
        I, im, M, C, G = load(split, int(mx)); a = np.array([(m == 1).mean() for m in M]); print(len(I), 'images', len(M), 'objects; area of part and whole (median, %)', 100 * np.median(a[::2]), 100 * np.median(a[1::2]), 'ratio', np.percentile(a[1::2] / a[::2], [10, 50, 90]).round(1)); sys.exit()
    import motset; motset.load = lambda S_, which, *a, **k: load(split, int(mx)); st = f'motion_pin2{split}'                # the sets of motion bring their own clicks; these do too
    sys.argv = {'ask': [HERE + '/ask9.py', S, *sys.argv[5:7], st, *sys.argv[7:8]], 'one': [HERE + '/score9.py', S, *sys.argv[5:7], st, *sys.argv[7:]], 'sam': [HERE + '/samask.py', S, st, *sys.argv[5:]]}[what]; runpy.run_path(sys.argv[0], run_name='__main__')
