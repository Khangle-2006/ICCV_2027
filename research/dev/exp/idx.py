import sys, os; S = sys.argv[1]; sys.path.insert(0, '<ROUND4>/research'); os.environ.setdefault('KK_ROOT', S + '/r3work'); import looks, numpy as np
imgs, im, cen, masks, grp, g0 = looks.base(S, 'davis_train'); print(type(imgs), len(imgs), len(im), grp[:3], g0[:3] if hasattr(g0, '__len__') else g0)
u = {}
for j, g in enumerate(grp): u.setdefault(str(g), []).append(j)
for k, v in u.items(): print(k, v[:14], len(v))
