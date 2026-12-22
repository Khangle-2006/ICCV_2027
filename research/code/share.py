"""IoU after 1..5 clicks, mean per set and over the sets, and differences to the first model with intervals.  usage: share.py S MODEL..."""
import sys, numpy as np; S = sys.argv[1]; rng = np.random.default_rng(0); base = None
for m in sys.argv[2:]:
    c = [np.load(f'{S}/r5/exp/share/noc_{d}_{m}_p0.npz')['c'] * 100 for d in ('spelke_dev', 'coco_dev', 'davis_train')]; v = np.stack([x.mean(0) for x in c]); t = f'{m:6s} ' + ' | '.join(' '.join(f'{a:.1f}' for a in r) for r in v) + ' | mean ' + ' '.join(f'{a:.2f}' for a in v.mean(0))
    if base is None: base = c
    else: b = np.array([np.mean([(x - y)[rng.integers(0, len(x), len(x))].mean(0) for x, y in zip(c, base)], 0) for _ in range(2000)]); t += ' | minus first ' + ' '.join(f'{d:+.1f} [{l:.1f}, {h:.1f}]' for d, l, h in zip(np.mean([(x - y).mean(0) for x, y in zip(c, base)], 0), *np.percentile(b, [2.5, 97.5], axis=0)))
    print(t)
