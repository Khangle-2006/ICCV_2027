"""Poke-prompted segmentation tests shared by every method: SpelkeBench (single images, centroid pokes) and DAVIS-2017."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import os
KK = os.environ.get('KK_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn.functional as F
from scipy import ndimage

SP = KK + '/data/spelke'; FE = KK + '/data/feat'; ROOT = KK + '/data/DAVIS'


class Spelke:
    """547 images, 2504 segments. Masks live on the 32x32 token grid; IoU is the exact pixel IoU of the
    nearest-upsampled token mask, computed from each segment's per-token coverage."""

    def __init__(self, dev=147, seed=0):
        z = np.load(f'{SP}/feat.npz'); g = np.load(f'{SP}/gt.npz')
        self.feat = z['feat']; self.gh = self.gw = self.feat.shape[1]; self.N = self.gh * self.gw
        self.cov = g['cov'].astype(np.float32); self.img = g['img_id']; self.poke = g['poke']; self.src = g['src']
        perm = np.random.default_rng(seed).permutation(len(self.feat)); self.is_dev = np.zeros(len(self.feat), bool); self.is_dev[perm[:dev]] = True
        self.seg_dev = self.is_dev[self.img]

    def tokens(self, i):
        return F.normalize(torch.from_numpy(self.feat[i]).float(), dim=-1).reshape(self.N, -1)

    def scores(self, fn, images=None):
        """fn(u (N,C), gh, gw, pokes list) -> array (n_pokes, N). Returns scores for every segment (NaN rows if skipped)."""
        S = {}
        for i in (range(len(self.feat)) if images is None else images):
            idx = np.flatnonzero(self.img == i)
            if not len(idx): continue
            o = fn(self.tokens(i), self.gh, self.gw, [int(p) for p in self.poke[idx]])
            for k, v in (o.items() if isinstance(o, dict) else [('', o)]):
                if k not in S: S[k] = np.full((len(self.poke), self.N), np.nan, np.float32)
                S[k][idx] = np.asarray(v)
        return S if list(S) != [''] else S['']

    def iou(self, S, thr, cc=False, idx=None):
        idx = np.arange(len(S)) if idx is None else idx; out = np.zeros(len(idx), np.float32)
        for n, k in enumerate(idx):
            m = S[k] > thr; p = self.poke[k]
            if cc:
                lab, _ = ndimage.label(m.reshape(self.gh, self.gw)); l = lab.reshape(-1)[p]
                m = (lab.reshape(-1) == l) if l > 0 else np.zeros(self.N, bool)
            m[p] = True
            inter = self.cov[k][m].sum(); out[n] = inter / (m.sum() + self.cov[k].sum() - inter)
        return out

    def evaluate(self, S, grid=None):
        """Threshold chosen on the dev images, result reported on the held-out test images."""
        dev = np.flatnonzero(self.seg_dev & ~np.isnan(S[:, 0])); test = np.flatnonzero(~self.seg_dev & ~np.isnan(S[:, 0])); res = {}
        if grid is None:
            grid = np.quantile(S[dev][::3], np.linspace(0.3, 0.999, 50))
        for cc in (False, True):
            best = max((float(self.iou(S, t, cc, dev).mean()), float(t)) for t in grid)
            per = self.iou(S, best[1], cc, test); k = '_cc' if cc else ''
            res['dev' + k] = best[0]; res['thr' + k] = best[1]; res['test' + k] = float(per.mean()); res['per' + k] = per
            for s in ('entityseg', 'openx'):
                res[f'test_{s}{k}'] = float(per[self.src[test] == s].mean())
        res['n_test'] = len(test); res['n_dev'] = len(dev)
        return res


def davis_load(split):
    D = {}
    for v in [l.strip() for l in open(f'{ROOT}/ImageSets/2017/{split}.txt')]:
        z = np.load(f'{FE}/{v}.npz'); D[v] = (torch.from_numpy(z['feat']), z['lab'], z['cov'])
    return D


def davis_records(fn, D, seed, every, per_obj, gh=18, gw=32):
    """Pokes inside annotated instances; two targets per poke: the instance, and the connected foreground group."""
    rng = np.random.default_rng(seed); rec = {}; N = gh * gw
    for v, (f, lab, cov) in D.items():
        for t in range(0, len(f), every):
            u = F.normalize(f[t].float(), dim=-1).reshape(N, -1); L = lab[t].reshape(-1); C = cov[t].reshape(-1)
            cc, _ = ndimage.label((L > 0).reshape(gh, gw)); cc = cc.reshape(-1); pk, gts = [], []
            for k in np.unique(L):
                if k == 0: continue
                gt = L == k; core = np.flatnonzero(gt & (C >= 0.7))
                if gt.sum() < 6 or len(core) == 0: continue
                for p in rng.choice(core, size=min(per_obj, len(core)), replace=False):
                    pk.append(int(p)); gts.append((gt, cc == cc[int(p)]))
            if pk:
                o = fn(u, gh, gw, pk)
                for key, sc in (o.items() if isinstance(o, dict) else [('', o)]):
                    rec.setdefault(key, []).extend((v, p, np.asarray(sc)[i], gts[i][0], gts[i][1]) for i, p in enumerate(pk))
    return rec if list(rec) != [''] else rec['']


def davis_miou(rec, thr, cc=False, target=3, gh=18, gw=32, per=False):
    out = []
    for r in rec:
        p, sc, gt = r[1], r[2], r[target]; pr = sc > thr
        if cc:
            lab, _ = ndimage.label(pr.reshape(gh, gw)); l = lab.reshape(-1)[p]
            pr = (lab.reshape(-1) == l) if l > 0 else np.zeros(gh * gw, bool)
        pr[p] = True; out.append((pr & gt).sum() / (pr | gt).sum())
    return np.array(out) if per else float(np.mean(out))


def davis_evaluate(rtr, rva):
    """Threshold chosen on training-video pokes, result on validation videos; instance target and group target."""
    res = {}; grid = np.quantile(np.concatenate([r[2] for r in rtr[::7]]), np.linspace(0.02, 0.995, 60))
    for name, tg in (('inst', 3), ('group', 4)):
        for cc in (False, True):
            best = max((davis_miou(rtr, t, cc, tg), t) for t in grid); thr = best[1]; k = f'{name}{"_cc" if cc else ""}'
            per = davis_miou(rva, thr, cc, tg, per=True); res[k] = float(per.mean()); res['per_' + k] = per; res['train_' + k] = float(best[0])
    res['n'] = len(rva); res['vid'] = np.array([r[0] for r in rva])
    return res


def boot_ci(per_a, per_b, groups, n=2000, seed=0):
    """Paired difference a - b with a 95% interval, resampling whole groups (images or videos)."""
    rng = np.random.default_rng(seed); ug = np.unique(groups); d = per_a - per_b
    gm = np.array([d[groups == g].sum() for g in ug]); gn = np.array([(groups == g).sum() for g in ug])
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(ug), len(ug)); bs.append(gm[i].sum() / gn[i].sum())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
