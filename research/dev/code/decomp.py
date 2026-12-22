"""Where does the remaining error sit? From cached readings of the dev sets (3 seeds):
coverage = 1 - best region available; selection = best available - chosen; and how much of it can be seen per zoom."""
import sys, numpy as np, os
S = sys.argv[1]
for st, base in (('spelke_dev', 1024), ('coco_dev', 1024), ('davis_train', 576)):
    R = []
    for s in range(3):
        d = np.load(f'{S}/r4/looks/c8_{st}_r3_order_s{s}.npz'); f = np.load(f'{S}/r4/looks/final_{st}_Gnoim_s{s}.npz' if not os.path.exists(f'{S}/r4/looks/final_{st}_G_s{s}.npz') else f'{S}/r4/looks/final_{st}_G_s{s}.npz')
        iou = d['iou']                                                     # n,L,T,K
        n, L, T, K = iou.shape; ch = f['all looks']; best1 = iou[:, 0].max(-1); best = iou.transpose(0, 2, 1, 3).reshape(n, T, -1).max(-1)
        perz = iou.max(-1)                                                 # n,L,T
        R.append([ch.mean(0), best1.mean(0), best.mean(0), perz.mean(0)]); area = d['tot'][:, 0] / base
    ch, b1, b, pz = [np.mean([r[i] for r in R], 0) for i in range(4)]
    print(st, 'n', n, '| chosen', ch.round(3), '| best region, zoom 1', b1.round(3), '| best region, 4 zooms', b.round(3), '| per zoom (instance)', pz[:, 0].round(3), '| median area', np.median(area).round(3))
    print('    error budget (instance): coverage', round(1 - b[0], 3), ' selection', round(b[0] - ch[0], 3), '' if T == 1 else f'| group: coverage {1 - b[1]:.3f} selection {b[1] - ch[1]:.3f}')
    q = np.digitize(area, np.quantile(area, [.25, .5, .75])); iou = d['iou']; best = iou[:, :, 0].max((1, 2)); c = f['all looks'][:, 0]
    print('    by size quartile: chosen', [round(float(c[q == i].mean()), 3) for i in range(4)], 'best', [round(float(best[q == i].mean()), 3) for i in range(4)], 'area edges', np.quantile(area, [.25, .5, .75]).round(3))
