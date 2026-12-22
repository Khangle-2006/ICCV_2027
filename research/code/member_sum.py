"""Summary of member9.py: reliability of the believed chance that a ring belongs to the region, Brier score, skill over a forecaster that knows the sizes of the set but not the picture, and where the true size falls in the belief.
Every poke has the weight 1; within a poke the rings are weighted by their width on the log scale of sizes (times the part on which the truth is decided).
usage: member_sum.py DIR OUT.json TAG[,TAG2..] SET...     (several tags: seeds; their numbers are averaged, intervals resample groups of pokes with all seeds together)"""
import sys, glob, json, math, numpy as np; D, out, tags = sys.argv[1], sys.argv[2], sys.argv[3].split(','); J = {}


def loo(x, w, grp):
    g, i = np.unique(grp, return_inverse=True); a, b = np.zeros((len(g), x.shape[1])), np.zeros((len(g), x.shape[1])); np.add.at(a, i, x * w); np.add.at(b, i, w); return ((a.sum(0)[None] - a) / np.maximum(b.sum(0)[None] - b, 1e-9))[i]


def one(st, tag):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{D}/member_{st}_{tag}_p*.npz'))]
    if not F: return None
    R = {k: np.concatenate([f[k] for f in F]) for k in F[0].files}; o = R['idx'].argsort(); R = {k: v[o] for k, v in R.items()}; assert len(np.unique(R['idx'])) == len(o) and R['idx'][-1] == len(o) - 1, (st, tag, 'parts are missing')
    tail, sh, dec, size, t = (R[k].astype(float) for k in ('tail', 'share', 'dec', 'size', 't')); n = len(t); dup = np.diff(size, axis=1, prepend=0) <= 0; lw = np.where(dup, 0, np.diff(np.log(np.maximum(size, 1)), axis=1, prepend=0)); lw[:, 0] = np.where(dup[:, 0], 0, np.median(lw[lw > 0])); ww = lw * dec; ok = ww.sum(1) > 0; ww = ww / np.maximum(ww.sum(1, keepdims=True), 1e-9)
    B = np.log(np.maximum(size * R['unit'][:, None], 1e-9)); e = np.linspace(math.log(1e-4), 0, 33); b = np.clip(np.digitize(B, e) - 1, 0, 31); X, W = np.zeros((n, 32)), np.zeros((n, 32)); [(np.add.at(X, (np.arange(n), b[:, j]), sh[:, j] * ww[:, j]), np.add.at(W, (np.arange(n), b[:, j]), ww[:, j])) for j in range(size.shape[1])]
    pr = np.take_along_axis(loo(X / np.maximum(W, 1e-9), W, R['group']), b, 1); bs = lambda f: ((f - sh) ** 2 * ww).sum(1); p = -np.diff(tail, axis=1, append=0); ls, lt = np.log(np.maximum(size, 1)), np.log(np.maximum(t, .5)); pos = np.array([np.interp(lt[i], ls[i], p[i].cumsum() - p[i] / 2) if lt[i] < ls[i, -1] else 1. for i in range(n)]); x = (p * ls).sum(1) + np.log(R['unit']); y = lt + np.log(R['unit'])
    return dict(n=n, group=R['group'], brier=bs(tail), prior=bs(pr), tail=tail, sh=sh, ww=ww, pos=pos, x=x, y=y, ok=ok, val=R['val'], iou=R['iou'])


def boot(f, grp, n=2000):
    g, i = np.unique(grp, return_inverse=True); r = np.random.default_rng(0).integers(len(g), size=(n, len(g))); return [float(v) for v in np.quantile([f(np.bincount(k, minlength=len(g))[i].astype(float)) for k in r], (.025, .975))]


for st in sys.argv[4:]:
    L = [x for x in (one(st, t) for t in tags) if x]
    if not L: continue
    g = L[0]['group']; av = lambda k: np.mean([x[k] for x in L], 0); bt, bp = av('brier'), av('prior'); skill = lambda w: 1 - (w * bt).sum() / (w * bp).sum(); one_ = np.ones(len(bt)); o = dict(n=len(bt), seeds=len(L), brier=float(bt.mean()), prior=float(bp.mean()), skill=float(skill(one_)), skill_ci=boot(skill, g)); rel = []
    for lo in range(10):
        a = [(x['tail'] >= lo / 10) & ((x['tail'] < (lo + 1) / 10) | (lo == 9)) for x in L]; w = np.mean([(x['ww'] * m).sum() for x, m in zip(L, a)]); rel.append([float(np.mean([(x['tail'] * x['ww'] * m).sum() for x, m in zip(L, a)]) / max(w, 1e-9)), float(np.mean([(x['sh'] * x['ww'] * m).sum() for x, m in zip(L, a)]) / max(w, 1e-9)), float(w / len(bt))])
    o['rel'] = rel; o['ece'] = float(sum(abs(a - b) * w for a, b, w in rel)); pos = np.stack([x['pos'] for x in L]); o['in50'], o['in80'], o['below'], o['above'] = (float(v) for v in ((abs(pos - .5) <= .25).mean(), (abs(pos - .5) <= .4).mean(), (pos < .1).mean(), (pos > .9).mean())); o['cover'] = [float((abs(pos - .5) <= c / 20 + 1e-9).mean()) for c in range(1, 11)]; o['in80_ci'] = boot(lambda w: (w * (abs(pos - .5) <= .4).mean(0)).sum() / w.sum(), g); rk = lambda v: v.argsort().argsort(); o['rank'] = float(np.mean([np.corrcoef(rk(x['x']), rk(x['y']))[0, 1] for x in L])); o['bias_log2'] = float(np.mean([(x['x'] - x['y']).mean() for x in L]) / math.log(2)); o['err_log2'] = float(np.mean([np.median(abs(x['x'] - x['y'])) for x in L]) / math.log(2)); o['one_log2'] = float(np.mean([np.median(abs(np.median(x['y']) - x['y'])) for x in L]) / math.log(2)); o['val'], o['iou'] = float(100 * av('val').mean()), float(100 * av('iou').mean()); J[st] = o
    print(f"{st} {o['n']} pokes, {o['seeds']} seeds | Brier {o['brier']:.4f}, knowing only the sizes {o['prior']:.4f}, skill {o['skill']:.2f} [{o['skill_ci'][0]:.2f}, {o['skill_ci'][1]:.2f}] | ECE {o['ece']:.3f} |", ' '.join(f'{a:.2f}/{b:.2f}' for a, b, _ in rel), f"| in 50 % {o['in50']:.2f}, in 80 % {o['in80']:.2f} [{o['in80_ci'][0]:.2f}, {o['in80_ci'][1]:.2f}], truth below {o['below']:.2f}, above {o['above']:.2f} | rank {o['rank']:.2f}, bias {o['bias_log2']:.2f}, error {o['err_log2']:.2f} (one size {o['one_log2']:.2f}) octaves | value {o['val']:.1f}, reached {o['iou']:.1f}")
json.dump(J, open(out, 'w'), indent=1)
