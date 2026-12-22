"""Appendix examples of the third cue: SAM 2.1 on SpelkeBench, pokes of the 400 images that were not developed on, drawn at random
(seed fixed before drawing) among the pokes where the two cues of SAM 2.1 (Q |A|^g) and Eq. 8 (V Q^a |A|^g) pick different masks.
Per poke: what people marked | the three masks of SAM 2.1 and the one Q |A|^g picks | the one Eq. 8 picks. Exponents as frozen on the
development sets (combo_sam21_l.json); V of LIGH seed 0. Everything is read from disk; no network is run, nothing is scored again.
usage: fig_third.py S DIR COMBO.json OUT.pdf [seed 0] [rows 2] [per_row 4] [STATS.json]      DIR: files of prop2.py and pick9.py (sealed/pick); STATS: also write the counts there and a PNG beside OUT
VI=1: Vietnamese labels (the report)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, glob, json
S, DIR, CJ, out = sys.argv[1:5]; seed, rows, per = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((5, 0), (6, 2), (7, 4)))
sys.path.insert(0, HERE); os.environ['SEALED'] = 'open'; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, official; from matplotlib.patheffects import withStroke
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Nimbus Sans', 'Arial', 'DejaVu Sans'], 'font.size': 6.6, 'pdf.fonttype': 42})
BLUE, ORANGE, INK, GREY = '#257de0', '#f47230', '#191919', '#8a94a3'; rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255; VI = os.environ.get('VI') == '1'
def npz(stem, keys):
    F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{DIR}/{stem}.npz'))]; r = {k: np.concatenate([f[k] for f in F]) for k in keys}; o = r['idx'].argsort(); return {k: v[o] for k, v in r.items()}
E = json.load(open(CJ))['exponents']; gc = E['cheap'][1]; a_, g_ = E['ours'][:2]
P, V = npz('prop_spelke_all_sam21_l_p*', ('idx', 'U', 'Q', 'A', 'F', 'im', 'click')), npz('value_spelke_all_sam21_l_final_s0', ('idx', 'V'))
assert np.array_equal(P['idx'], V['idx'])
D_ = official.load(S, 'all'); test = {d[0] for d in official.load(S, 'test')}; first = np.r_[0, np.cumsum([len(d[2]) for d in D_])]; fresh = np.array([D_[k][0] in test for k in P['im']])
lg = lambda x: np.log(x[:, :3].astype(float).clip(1e-6, 1))
cheap = (lg(P['Q']) + gc * lg(P['A'])).argmax(1); ours = (np.log(V['V'][:, :3].astype(float).clip(1e-6)) + a_ * lg(P['Q']) + g_ * lg(P['A'])).argmax(1)
U = P['U'][:, :3].astype(float); r = np.arange(len(U)); dis = fresh & (cheap != ours); du = U[r, ours] - U[r, cheap]
print(f'exponents: cheap g={gc}; ours a={a_} g={g_}'); print(f'fresh pokes {fresh.sum()}, disagree {dis.sum()} ({100 * dis.sum() / fresh.sum():.1f} %); '
      f'Eq. 8 better {100 * (du[dis] > 0).mean():.1f} %, worse {100 * (du[dis] < 0).mean():.1f} %, mean change in the disagreements {100 * du[dis].mean():+.1f} IoU points; over all fresh pokes {100 * du[fresh].mean():+.2f}')
rng = np.random.default_rng(seed); im = rng.permutation(np.unique(P['im'][dis]))[:per * rows]; J = [int(rng.choice(np.flatnonzero(dis & (P['im'] == k)))) for k in im]
bits = lambda b: np.unpackbits(b, axis=-1).astype(bool)
def shade(img, m, col): g = img.astype(float) / 255; return np.where(m[..., None], .58 * g + .42 * rgb(col), .4 * g.mean(-1, keepdims=True) + .54)
def outline(ax, m, col, lw=.9): m.any() and not m.all() and ax.contour(m.astype(float), [.5], colors=[col], linewidths=lw)
def note(ax, v): ax.text(.04, .04, f'{v:.2f}'.replace('.', ',') if VI else f'{v:.2f}', transform=ax.transAxes, color='white', fontsize=6.2, va='bottom', path_effects=[withStroke(linewidth=1.7, foreground=INK)], zorder=7)
W = 6.875; nc = 3 * per; gap = .084; cw = (W - gap * (per - 1)) / nc
fig, ax = plt.subplots(rows, nc, figsize=(W, rows * cw + .17), squeeze=False); B_, got = [], []
for n, j in enumerate(J):
    A = ax[n // per, 3 * (n % per):3 * (n % per) + 3]; k = P['im'][j]; key, img, seg, cen = D_[k]; gt = seg[j - first[k]]; M = bits(P['F'][j][:3]); c, o = int(cheap[j]), int(ours[j])
    z = gt | M[c] | M[o]; ys, xs = np.flatnonzero(z.any(1)), np.flatnonzero(z.any(0)); side = int(min(256, max(88, 1.35 * max(ys[-1] - ys[0], xs[-1] - xs[0]) + 1)))
    y0, x0 = (int(np.clip((v[0] + v[-1] + 1) / 2 - side / 2, 0, 256 - side)) for v in (ys, xs)); B_.append((x0, y0, side)); got.append((U[j, c], U[j, o]))
    A[0].imshow(shade(img, gt, GREY)); outline(A[0], gt, INK, .8)
    A[1].imshow(shade(img, M[c], ORANGE)); [outline(A[1], M[i], ORANGE if i == c else INK, 1.1 if i == c else .6) for i in (2, 1, 0)]; note(A[1], U[j, c])
    A[2].imshow(shade(img, M[o], BLUE)); outline(A[2], M[o], BLUE, 1.1); note(A[2], U[j, o])
    x, y = P['click'][j] * 256 - .5; [a.plot([x], [y], 'o', ms=3.3, mfc=INK, mec='white', mew=.8, zorder=5) for a in A]
    print(key, j, 'two cues %.2f  Eq. 8 %.2f  best %.2f' % (U[j, c], U[j, o], U[j].max()))
for a in ax.flat: a.set_xticks([]); a.set_yticks([]); [v.set_visible(False) for v in a.spines.values()]
T = ('vùng đúng', 'hai tín hiệu', 'thêm niềm tin') if VI else ('truth', r'$Q\,|A|^\gamma$', 'Eq. (8)')
for j in range(nc): ax[0, j].set_title(T[j % 3], fontsize=6.3, pad=2.2, color=INK)
for n, (x0, y0, s_) in enumerate(B_): [(a.set_xlim(x0 - .5, x0 + s_ - .5), a.set_ylim(y0 + s_ - .5, y0 - .5)) for a in ax[n // per, 3 * (n % per):3 * (n % per) + 3]]
top = 1 - .17 / fig.get_size_inches()[1]
for rr in range(rows):
    for cc in range(nc): ax[rr, cc].set_position([(cc * cw + gap * (cc // 3)) / W + .001, top - (rr + 1) * top / rows + .004, cw / W - .0035, top / rows - .012])
fig.savefig(out, dpi=300); JS = sys.argv[8] if len(sys.argv) > 8 else None; JS and fig.savefig(out.replace('.pdf', '.png'), dpi=200)
print('shown: two cues %.3f, Eq. 8 %.3f' % tuple(np.mean(got, 0)))
JS and json.dump(dict(fresh=int(fresh.sum()), dis=int(dis.sum()), dis_pct=100 * dis.sum() / fresh.sum(), better_pct=100 * (du[dis] > 0).mean(), worse_pct=100 * (du[dis] < 0).mean(), dis_mean=100 * du[dis].mean(), all_mean=100 * du[fresh].mean(), shown=len(J), shown_better=int(sum(b > a for a, b in got)), exponents=dict(cheap_g=gc, a=a_, g=g_), seed=seed), open(JS, 'w'), indent=1)
