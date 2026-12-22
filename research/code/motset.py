"""Motion in videos that were never trained on, as a test set: one poke per anchor frame on something that moved; the target is what moved with it.
load(S, 'dev')  : the 5 % of the Kinetics training parts whose clips are held out (clip number divisible by 20)
load(S, 'test') : Kinetics parts p6 and p7 (2,000 clips, used for nothing else in this round)
load(S, 'home') : the held-out 5 % of the household videos
-> images, image of every poke, masks 256 x 256 (1 moved with the poke, 0 did not, -1 evidence too weak), pokes as fractions (x, y), clip of every poke"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys; sys.path.insert(0, HERE)
import numpy as np, torch, gh, aug9


class Bare: ps = 8


@torch.no_grad()
def load(S, which, seed=0, sure=2., mx=None):
    parts, held = {'dev': ([f'p{i}' for i in range(6)], True), 'test': (['p6', 'p7'], None), 'home': ([f'c{i}' for i in range(100, 104)], True)}[which]; D = aug9.Aug(S, parts, dev='cpu', held=bool(held), bb=Bare()); idx = D.mov if held else torch.from_numpy(np.flatnonzero((D.pw.sum(1) > 0).numpy())); g = torch.Generator().manual_seed(seed); I, M, C, K = [], [], [], []
    for a in range(0, len(idx), 64):
        j = idx[a:a + 64]; b = len(j); _, y, v, pw = D.window(j, 32, torch.ones(b), g); H = y.shape[1]; y, v, pw = y.permute(0, 1, 3, 4, 2).reshape(b, H, 1024, 2), v.reshape(b, H, 1024), pw.reshape(b, 1024); ok = pw.sum(1) > 0; pk = torch.multinomial(pw + 1e-12, 1, replacement=True, generator=g); l, on = gh.evidence(y, v, pk); l = gh.connect(l, pk, 32, 32)[:, 0]
        for q in range(b):
            if not (ok[q] and on[q, 0]): continue
            t = l[q].reshape(32, 32); m = torch.where(t > sure, 1, torch.where(t < -sure, 0, -1)).to(torch.int8)
            if int((m == 1).sum()) < 1: continue
            p = int(pk[q, 0]); m[p // 32, p % 32] = 1; I.append(D.img[j[q]].numpy()); M.append(m.repeat_interleave(8, 0).repeat_interleave(8, 1).numpy()); C.append(((p % 32 + .5) / 32, (p // 32 + .5) / 32)); K.append(int(D.clip[j[q]]))
    if mx and mx < len(I): s = np.sort(np.random.default_rng(3).permutation(len(I))[:mx]); I, M, C, K = ([x[i] for i in s] for x in (I, M, C, K))
    return I, np.arange(len(I)), M, np.array(C), np.array(K)


if __name__ == '__main__':
    import sys, time; t = time.time()
    for w in sys.argv[2].split(','): I, im, M, C, K = load(sys.argv[1], w); a = np.array([(m == 1).mean() for m in M]); u = np.array([(m == -1).mean() for m in M]); print(w, 'pokes', len(I), 'clips', len(np.unique(K)), 'share that moved (10/50/90 %)', np.percentile(a, [10, 50, 90]).round(3), 'undecided', round(float(u.mean()), 3), f'{time.time() - t:.0f}s')
