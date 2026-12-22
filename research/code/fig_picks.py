"""Main-text examples: pokes of SpelkeBench drawn at random (seed fixed beforehand) from the 400 images that were not developed on. What people marked | the three masks of SAM 2.1 and the one it trusts most | the one that our stop picks | our own answer.
usage: fig_picks.py S DIR OUT.pdf [seed 0] [rows 2] [A_EXP G_EXP]       DIR: files of prop2.py, pick9.py, chain9m.py; all from disk, no network is run. Our pick: V * Q^a * A^g (a = g = 0: Eq. 6 alone)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, glob; S, DIR, out = sys.argv[1:4]; seed, rows = (int(sys.argv[4]) if len(sys.argv) > 4 else 0), (int(sys.argv[5]) if len(sys.argv) > 5 else 2); a_, g_ = (float(sys.argv[6]), float(sys.argv[7])) if len(sys.argv) > 7 else (0., 0.); sys.path.insert(0, HERE); os.environ['SEALED'] = 'open'; os.environ.setdefault('KK_ROOT', S + '/r3work')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, official; from matplotlib.patheffects import withStroke
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Nimbus Sans', 'Arial', 'DejaVu Sans'], 'font.size': 6.6, 'pdf.fonttype': 42}); BLUE, ORANGE, AQUA, INK, GREY = '#257de0', '#f47230', '#00b894', '#191919', '#8a94a3'; rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255; VI = os.environ.get('VI') == '1'
def npz(stem, keys): F = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f'{DIR}/{stem}.npz'))]; r = {k: np.concatenate([f[k] for f in F]) for k in keys}; o = r['idx'].argsort(); return {k: v[o] for k, v in r.items()}
P, V, C = npz('prop_spelke_all_sam21_l_p*', ('idx', 'U', 'Q', 'A', 'F', 'im', 'click')), npz('value_spelke_all_sam21_l_final_s0', ('idx', 'V')), npz('chain_spelke_all_final_s0_p*', ('idx', 'T', 'U')); D_ = official.load(S, 'all'); test = {d[0] for d in official.load(S, 'test')}; first = np.r_[0, np.cumsum([len(d[2]) for d in D_])]; fresh = np.array([D_[k][0] in test for k in P['im']])
rng = np.random.default_rng(seed); im = rng.permutation(np.unique(P['im'][fresh]))[:3 * rows]; J = [int(rng.choice(np.flatnonzero(P['im'] == k))) for k in im]; bits = lambda b: np.unpackbits(b, axis=-1).astype(bool)
fig, ax = plt.subplots(rows, 12, figsize=(6.875, rows * 6.875 / 12.3 + .17), squeeze=False); w = 6.875 / 12.3


def shade(img, m, col): g = img.astype(float) / 255; return np.where(m[..., None], .58 * g + .42 * rgb(col), .4 * g.mean(-1, keepdims=True) + .54)
def outline(ax, m, col, lw=.9): m.any() and not m.all() and ax.contour(m.astype(float), [.5], colors=[col], linewidths=lw)
def note(ax, v): ax.text(.04, .04, f'{v:.2f}', transform=ax.transAxes, color='white', fontsize=6.2, va='bottom', path_effects=[withStroke(linewidth=1.7, foreground=INK)], zorder=7)


U, B_ = [], []
for n, j in enumerate(J):
    A = ax[n // 3, 4 * (n % 3):4 * (n % 3) + 4]; k = P['im'][j]; key, img, seg, cen = D_[k]; gt = seg[j - first[k]]; M = bits(P['F'][j][:3]); own = int(P['Q'][j][:3].argmax()); ours = int((np.log(V['V'][j][:3].clip(1e-6)) + a_ * np.log(P['Q'][j][:3].clip(1e-6, 1)) + g_ * np.log(P['A'][j][:3].clip(1e-6, 1))).argmax()); T = bits(C['T'][j]); z = gt | M[own] | M[ours] | T; ys, xs = np.flatnonzero(z.any(1)), np.flatnonzero(z.any(0)); side = int(min(256, max(88, 1.35 * max(ys[-1] - ys[0], xs[-1] - xs[0]) + 1))); y0, x0 = (int(np.clip((v[0] + v[-1] + 1) / 2 - side / 2, 0, 256 - side)) for v in (ys, xs)); B_.append((x0, y0, side)); U.append((P['U'][j][own], P['U'][j][ours], C['U'][j]))
    A[0].imshow(shade(img, gt, GREY)); outline(A[0], gt, INK, .8)
    A[1].imshow(shade(img, M[own], ORANGE)); [outline(A[1], M[i], ORANGE if i == own else INK, 1.1 if i == own else .6) for i in (2, 1, 0)]; note(A[1], P['U'][j][own])
    A[2].imshow(shade(img, M[ours], BLUE)); outline(A[2], M[ours], BLUE); note(A[2], P['U'][j][ours]); A[3].imshow(shade(img, T, AQUA)); outline(A[3], T, AQUA); note(A[3], C['U'][j])
    x, y = P['click'][j] * 256 - .5; [a.plot([x], [y], 'o', ms=3.3, mfc=INK, mec='white', mew=.8, zorder=5) for a in A]; print(key, j, 'own %.2f ours %.2f answer %.2f' % U[-1], 'best', round(float(P['U'][j][:3].max()), 2))
for a in ax.flat: a.set_xticks([]); a.set_yticks([]); [v.set_visible(False) for v in a.spines.values()]
for j, t in enumerate((('vùng đúng', 'SAM 2.1', 'LIGH chọn', 'LIGH vẽ') if VI else ('truth', 'its own pick', 'our pick', 'our answer')) * 3): ax[0, j].set_title(t, fontsize=6.3, pad=2.2, color=INK)
for n, (x0, y0, s_) in enumerate(B_): [(a.set_xlim(x0 - .5, x0 + s_ - .5), a.set_ylim(y0 + s_ - .5, y0 - .5)) for a in ax[n // 3, 4 * (n % 3):4 * (n % 3) + 4]]
top = 1 - .17 / fig.get_size_inches()[1]
for r in range(rows):
    for c in range(12): ax[r, c].set_position([(c * w + .084 * (c // 4)) / 6.875 + .001, top - (r + 1) * top / rows + .004, w / 6.875 - .0035, top / rows - .012])
fig.savefig(out, dpi=300); fig.savefig(out.replace('.pdf', '.png'), dpi=200); print('mean of these', np.mean(U, 0).round(3))
