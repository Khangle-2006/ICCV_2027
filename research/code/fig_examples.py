"""Examples from SpelkeBench, drawn at random (not chosen): first answer, two other answers, the question and the answer after its reply, the annotated segment.
usage: fig_examples.py S WEIGHTS BACKBONE_FILE OUT.pdf WHICH ROWS SEED      (WHICH: dev, or test once the test set has been scored; two examples per row; runs on the CPU)"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import HERE, ROOT, BIG
import sys, os; S, ck, bbf, out, which, rows, seed = sys.argv[1:8]; rows, seed = int(rows), int(seed); sys.path[:0] = [HERE, ROOT + '/code']; import numpy as np, cv2, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, official, ligh; torch.set_num_threads(int(os.environ.get('THREADS', 4))); from matplotlib.patheffects import withStroke
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Nimbus Sans', 'Arial', 'DejaVu Sans'], 'font.size': 6.6, 'pdf.fonttype': 42}); BLUE, ORANGE, AQUA, INK = '#257de0', '#f47230', '#00b894', '#191919'; rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255
D = official.load(S, which); rng = np.random.default_rng(seed); net = ligh.LIGH.load(ck, bbf, device='cpu'); E = []
for k in rng.permutation(len(D))[:2 * rows]:
    key, img, seg, cen = D[k]; j = int(rng.integers(len(seg))); c = np.clip(np.round(cen[j]), 0, 255); p = ((c[0] + .5) / 256, (c[1] + .5) / 256); s = net.look(img, p); a = s.answer(); more = s.alternatives(3)[1:]; q = s.ask(); iou = lambda m: float((m & seg[j]).sum() / (m | seg[j]).sum()); e = dict(img=img, gt=seg[j], poke=p, first=a.mask, value=a.value, iou=iou(a.mask), more=[m.mask for m in more], ious=[iou(m.mask) for m in more], q=None)
    if q: yes = bool(seg[j][int(q.xy[1] * 256), int(q.xy[0] * 256)]); s.reply(q, yes); b = s.answer(); e.update(q=q.xy, yes=yes, after=b.mask, iou2=iou(b.mask))
    E.append(e); print(key, j, f'IoU {e["iou"]:.2f}, value {a.value:.2f}, others {[round(v, 2) for v in e["ious"]]}, after the reply {e.get("iou2", -1):.2f}', flush=True)


def shade(img, m, col): g = img.astype(float) / 255; return np.where(m[..., None], .62 * g + .38 * rgb(col), .45 * g.mean(-1, keepdims=True) + .5)
def outline(ax, m, col, lw=1.): ax.contour(m.astype(float), [.5], colors=[col], linewidths=lw)
def dot(ax, p, col, t=None):
    x, y = p[0] * 256 - .5, p[1] * 256 - .5
    ax.plot([x], [y], 'o', ms=3.6 if t is None else 6.2, mfc=col, mec='white', mew=.8, zorder=5); t and ax.text(x, y + .5, t, color='white', ha='center', va='center', fontsize=5.6, fontweight='bold', zorder=6)
def note(ax, t): ax.text(4, 250, t, color='white', fontsize=6., va='bottom', path_effects=[withStroke(linewidth=1.6, foreground=INK)], zorder=7)


w = 6.875 / 8; fig, ax = plt.subplots(rows, 8, figsize=(6.875, rows * w + .16), squeeze=False)
for i, e in enumerate(E):
    A = ax[i // 2, 4 * (i % 2):4 * (i % 2) + 4]
    A[0].imshow(shade(e['img'], e['first'], BLUE)); outline(A[0], e['first'], BLUE); dot(A[0], e['poke'], BLUE); note(A[0], f'{e["iou"]:.2f}')
    A[1].imshow(e['img']); [outline(A[1], m, c, 1.2) for m, c in zip(e['more'], (ORANGE, AQUA))]; dot(A[1], e['poke'], BLUE); note(A[1], ' / '.join(f'{v:.2f}' for v in e['ious']))
    if e['q']: A[2].imshow(shade(e['img'], e['after'], BLUE)); outline(A[2], e['after'], BLUE); dot(A[2], e['poke'], BLUE); dot(A[2], e['q'], AQUA if e['yes'] else ORANGE, '+' if e['yes'] else '–'); note(A[2], f'{e["iou2"]:.2f}')
    else: A[2].imshow(e['img']); note(A[2], 'không hỏi' if os.environ.get('VI') == '1' else 'no question')
    A[3].imshow(shade(e['img'], e['gt'], '#8a94a3')); outline(A[3], e['gt'], INK, .8); dot(A[3], e['poke'], BLUE)
for a in ax.flat: a.set_xticks([]); a.set_yticks([]); [v.set_visible(False) for v in a.spines.values()]; a.set_xlim(-.5, 255.5); a.set_ylim(255.5, -.5)
for j, t in enumerate((('đáp án đầu', 'hai đáp án khác', 'sau một câu hỏi', 'vùng đúng') if os.environ.get('VI') == '1' else ('first answer', 'two other answers', 'after one question', 'annotated')) * 2): ax[0, j].set_title(t, fontsize=6.8, pad=2.5, color=INK)
g = .04; top = 1 - .16 / (rows * w + .16)
for r in range(rows):
    for c in range(8): x0 = (c * w + (.03 if c >= 4 else -.0)) / 6.875; ax[r, c].set_position([x0 + .0015, top - (r + 1) * top / rows + .0025, w / 6.875 - .006, top / rows - .006])
fig.savefig(out, dpi=300); fig.savefig(out.replace('.pdf', '.png'), dpi=170); print('mean IoU: first', round(float(np.mean([e['iou'] for e in E])), 3), 'written', out)
