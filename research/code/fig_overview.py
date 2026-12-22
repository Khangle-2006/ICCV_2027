"""Overview figure from real outputs (dump_fig.py).   usage: fig_overview.py DUMP.npz OUT.pdf j[,j]"""
import sys; src, out, js = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(',')]; import numpy as np, cv2, matplotlib; matplotlib.use('pdf'); import matplotlib.pyplot as plt; from matplotlib.patches import Rectangle
INK, MUTE, GRID, BLUE, ORANGE, AQUA = '#191919', '#666666', '#e4e4e4', '#257de0', '#f47230', '#00b894'; rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'Nimbus Sans', 'Arial', 'DejaVu Sans'], 'font.size': 7, 'axes.edgecolor': '#9c9c9c', 'axes.linewidth': .6, 'xtick.color': MUTE, 'ytick.color': MUTE, 'axes.labelcolor': MUTE, 'text.color': INK, 'xtick.major.width': .5, 'ytick.major.width': .5, 'xtick.major.size': 2, 'ytick.major.size': 2, 'pdf.fonttype': 42})
Z = np.load(src); RAMP = [rgb(h) for h in ('#0e3d7e', '#1757ac', '#2370cd', '#519ced', '#84b9f3', '#cce3fd')]


def small(I, w=520): s = w / I.shape[1]; return cv2.resize(I, (w, round(I.shape[0] * s)), interpolation=cv2.INTER_AREA)
def mask_on(I, M, col=BLUE, dim=.45):
    """the region in colour with a thin border, the rest dimmed"""
    h, w = I.shape[:2]; m = cv2.resize(M.astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR if M.shape[0] > h else cv2.INTER_NEAREST) > 0; o = I.astype(float); o[~m] = o[~m] * (1 - dim) + 255 * dim; o[m] = o[m] * .72 + rgb(col) * .28; c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); o = o.clip(0, 255).astype(np.uint8).copy(); cv2.drawContours(o, c, -1, tuple(int(v) for v in rgb(col)), 3, cv2.LINE_AA); return o
def poke(ax, x, y, good=True): ax.scatter([x], [y], s=26, color='white', zorder=5, linewidth=0); ax.scatter([x], [y], s=13, color=ORANGE if good else INK, zorder=6, linewidth=0)


fig, ax = plt.subplots(len(js), 6, figsize=(6.9, 1.27 * len(js)), gridspec_kw=dict(width_ratios=[1, 1, 1.15, 1, 1, 1], wspace=.06, hspace=.12), squeeze=False)
for r, j in enumerate(js):
    g = lambda k: Z[f'{j}_{k}']; I = small(g('img')); h, w = I.shape[:2]; cx, cy = g('cen') * (w, h); l, k = int(g('look')), int(g('stop')); win = g('win'); sh = g('shell'); ks, zo = g('ks'), g('zo'); A = ax[r]
    A[0].imshow(I); poke(A[0], cx, cy); P = max(2, round((win[0, 2] / win[0, 4]))) if False else None
    for q in range(4): y, x, H, W, th, tw = win[q]; ps = 16 if (H % 16 == 0 and W % 16 == 0 and H % 14) else 14; a, b = y / H * h, x / W * w; A[0].add_patch(Rectangle((b + 1, a + 1), tw * ps / W * w - 2, th * ps / H * h - 2, fill=False, ec='white', lw=1.3)); A[0].add_patch(Rectangle((b + 1, a + 1), tw * ps / W * w - 2, th * ps / H * h - 2, fill=False, ec=ORANGE if q == l else INK, lw=.7))
    y, x, H, W, th, tw = win[l]; ps = 16 if (H % 16 == 0 and W % 16 == 0 and H % 14) else 14; s = sh[l][:th * tw].reshape(th, tw).astype(float); gray = np.repeat(I.mean(2, keepdims=True), 3, 2); full = cv2.resize(gray.astype(np.uint8), (W, H)); o = full[y:y + th * ps, x:x + tw * ps].astype(float); S = cv2.resize(s, (tw * ps, th * ps), interpolation=cv2.INTER_NEAREST); cut = [k * f for f in (.25, .45, .65, .85, 1.001)] + [55]; prev = -1
    for c, e in zip(RAMP, cut): m = (S > prev) & (S <= e); o[m] = o[m] * .35 + c * .65; prev = e
    A[1].imshow(o.clip(0, 255).astype(np.uint8)); m = cv2.resize((s <= k).astype(np.uint8), (tw * ps, th * ps), interpolation=cv2.INTER_NEAREST); A[1].contour(m, [.5], colors=[ORANGE], linewidths=1.1); poke(A[1], cx / w * W - x, cy / h * H - y)
    B = A[2]; v, im1 = g('val'), g('imag'); hid = v > 1e-6
    for q in range(4):
        a = ks[q] / (win[q, 4] * win[q, 5]) * (win[q, 4] * ps / win[q, 2]) * (win[q, 5] * ps / win[q, 3]) * 100; n = int((np.diff(ks[q], prepend=0) > 0).sum()); B.plot(a[:n], v[q][:n], color=ORANGE if q == l else '#9c9c9c', lw=1.5 if q == l else .9, zorder=4 if q == l else 2)
        if q == l and q != 0: B.plot(a[:n], im1[q][:n], color=ORANGE, lw=.9, ls=(0, (3, 2)), zorder=3)
        if q == l: B.scatter([a[k]], [v[q][k]], s=16, color=ORANGE, zorder=6, edgecolor='white', linewidth=.8)
    B.set_xscale('log'); B.set_xlim(.04, 110); B.set_ylim(0, 1); B.set_xticks([.1, 1, 10, 100], ['0.1', '1', '10', '100 %']); B.minorticks_off(); B.set_yticks([0, .5, 1], ['0', '.5', '1']); B.spines[['top', 'right']].set_visible(False); B.grid(axis='y', color=GRID, lw=.5); B.set_axisbelow(True); B.tick_params(pad=1.5); p = B.get_position(); B.set_position([p.x0 + .028, p.y0 + .03, p.width - .036, p.height - .03])
    A[3].imshow(mask_on(I, g('mask'))); poke(A[3], cx, cy); al = g('alts'); A[4].imshow(mask_on(I, al[1] if len(js) > 1 or al[1].any() else al[2], AQUA)); poke(A[4], cx, cy); c2 = g('click2'); mh, mw = g('mask').shape; A[5].imshow(mask_on(I, g('mask2'))); poke(A[5], cx, cy); poke(A[5], c2[1] / mw * w, c2[0] / mh * h, bool(c2[2]))
    for q in (0, 1, 3, 4, 5): A[q].set_xticks([]); A[q].set_yticks([]); [sp.set_visible(False) for sp in A[q].spines.values()]
    if r == len(js) - 1: B.set_xlabel('size of the region (% of the image)', labelpad=1)
    if r == 0:
        for q, t in enumerate(('Look', 'Grow', 'Read: expected IoU', 'Halt', 'Another answer', 'A second click')): A[q].set_title(t, fontsize=7.5, pad=3, color=INK)
fig.savefig(out, bbox_inches='tight', pad_inches=.01, dpi=220)
