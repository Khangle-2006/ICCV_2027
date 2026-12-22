"""Contact sheet of the pictures that find_teaser.py found: the three answers of one poke as outlines, with the belief near each size.   usage: teaser_sheet.py DIR OUT.png [N]"""
import sys, glob, pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; D, out = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 40; E = [e for f in sorted(glob.glob(D + '/t*.pkl')) for e in pickle.load(open(f, 'rb'))]; G = []
for e in E:
    a = e['area']; r1, r2 = a[1] / max(a[0], 1e-6), a[2] / max(a[1], 1e-6); n = np.array(e['near'])
    if min(e['inside']) < .93 or e['q'] is None or a[0] < .004 or a[2] > .6: continue
    s = min(r1, 4) + min(r2, 4) + 6 * np.sort(n)[-2] + 3 * np.sort(n)[0] + 4 * e['q'][2]; G.append((s, e))
G = sorted(G, key=lambda x: -x[0])[:N]; print(len(E), 'pokes', len(G), 'kept'); fig, ax = plt.subplots(-(-len(G) // 8), 8, figsize=(16, 2.25 * -(-len(G) // 8)), squeeze=False)
for a in ax.flat: a.axis('off')
for a, (s, e) in zip(ax.flat, G):
    a.imshow(e['img']); [a.contour(m.astype(float), [.5], colors=[c], linewidths=1.5) for m, c in zip(e['masks'], ('#00b894', '#257de0', '#f47230'))]; a.plot(e['poke'][0] * 256, e['poke'][1] * 256, 'wo', mec='k', ms=5); a.plot(e['q'][0][0] * 256, e['q'][0][1] * 256, 'y*', mec='k', ms=8); a.set_title(f'{e["key"][:14]} {e["j"]} | {" ".join(f"{v:.2f}" for v in e["near"])} | yes {e["q"][1]:.2f}', fontsize=7)
plt.tight_layout(pad=.3); fig.savefig(out, dpi=75)
