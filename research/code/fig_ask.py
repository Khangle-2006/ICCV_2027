"""Questions: IoU after n replies, against what the theory allows.   usage: fig_ask.py S OUT.pdf SET:TITLE[,SET:TITLE...] TAG...   (TAGs: seeds, averaged)   env VI=1: Vietnamese labels, wider"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; S, out, sets = sys.argv[1:4]; tags = sys.argv[4:]; sets = [v.split(':') for v in sets.split(',')]; VI = bool(int(os.environ.get('VI', 0))); fs = 8.2 if VI else 6.6
plt.rcParams.update({'font.size': fs, 'font.family': 'sans-serif' if VI else 'serif', 'font.sans-serif': ['Liberation Sans', 'Nimbus Sans', 'Arial', 'DejaVu Sans'], 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6, 'pdf.fonttype': 42}); INK, MUTE = '#1f2328', '#6b7280'
W = dict(cut=('ours, Eq. (6)', 'LIGH, công thức (6)', '#2a78d6', '-', 'o'), half=('halve the belief', 'chia đôi niềm tin', '#eb6834', '-', 'v'), random=('random point', 'điểm ngẫu nhiên', '#8a94a3', '-', 's'), set=('best of $2^n$ answers', 'tốt nhất trong $2^n$ đáp án', '#1baf7a', '--', 'D'), user=('user clicks', 'người thấy lỗi rồi chọc', '#8b6b00', ':', '^'))


def load(st, tag, w):
    if st.startswith('two'):                                                                                                         # one click, two true answers: two.json of two_sum.py (already averaged over the seeds); env TWO=FILE
        import json; f = os.environ.get('TWO', BIG + '/out/two.json'); q = json.load(open(f)); return np.array([v[0] for v in q['mid' if w == 'half' else w]['both']])
    if w == 'half':                                                                                                                  # halving with ties resolved as in our own rule (engine9 'mid'): the stronger version, scored in files of its own
        v = load(st, tag + '_mid', 'mid')
        if v is not None: return v
        print('only the old halving (innermost of tied rings):', st, tag)
    f = sorted(glob.glob(f'{S}/r5/ask_{st}_{tag}_p*.npz') + glob.glob(f'{BIG}/sealed/ask_{st}_{tag}_p*.npz'))
    if not f: return None
    z = [np.load(x) for x in f]
    if w not in z[0].files: return None
    r = 100 * np.concatenate([q[w] for q in z]); g = np.concatenate([q['group'] for q in z]) if 'group' in z[0].files else np.arange(len(r)); return np.mean([r[g == c].mean(0) for c in np.unique(g)], 0) if st.startswith('motion') else r.mean(0)


n = len(sets); wide = n > 3; fig, ax = plt.subplots(1, n, figsize=(6.6, 2.35) if VI else (6.9, 1.5) if wide else (3.3, 1.64)); ax = np.atleast_1d(ax); span = []
for a, (st, title) in zip(ax, sets):
    for w, (en, vi, c, ls, mk) in W.items():
        v = [load(st, t, w) for t in tags]; v = [x for x in v if x is not None]
        if not v: continue
        m = np.mean(v, 0)[:4]; a.plot(range(len(m)), m, color=c, ls=ls, marker=mk, ms=3.6 if VI else 2.7, lw=1.5 if VI else 1.2, label=vi if VI else en, zorder=5 if w == 'cut' else 3, mec='white', mew=.4)
    a.set_title(title, fontsize=fs + .4, color=INK, pad=3); a.set_xticks(range(4)); a.set_xlabel('số câu hỏi $n$' if VI else 'replies $n$', color=MUTE, labelpad=1.5); a.grid(axis='y', color='#e5e7eb', lw=.5); a.set_axisbelow(True); a.tick_params(length=2, pad=1.5, color='#9ca3af', labelcolor=MUTE); span.append(a.get_ylim())
d = max(b - a for a, b in span)                                                                                                        # the same scale in every panel, so that slopes can be compared
for a, (lo, hi) in zip(ax, span): a.set_ylim((lo + hi - d) / 2, (lo + hi + d) / 2); a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
ax[0].set_ylabel('IoU (%)', color=MUTE, labelpad=1.5); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5 if wide and not VI else 3, frameon=False, fontsize=fs - .2, bbox_to_anchor=(.5, -.02), handlelength=1.9, columnspacing=.9, handletextpad=.4, labelspacing=.25); fig.tight_layout(rect=(0, .09 if wide and not VI else .15, 1, 1), w_pad=.5, pad=.25); fig.savefig(out); fig.savefig(out.replace('.pdf', '.png'), dpi=200 if VI else 300); print(out)
