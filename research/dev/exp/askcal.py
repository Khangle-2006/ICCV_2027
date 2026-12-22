"""Do the replies come as often as the belief says, and does a reply bring what was expected?   Our own questions on the test sets, per seed"""
import sys, glob, re, numpy as np; D = '<LIGH_BIG>/sealed/'
for st in ('spelke', 'motion_test', 'davis345'):
    for s in (0, 1, 2):
        p = sorted(glob.glob(f'{D}ask_{st}_final_s{s}_p*.npz'))
        if not p: continue
        Z = [np.load(q) for q in p]; Y = np.concatenate([z['Y'] for z in Z]); R = np.concatenate([z['cut'] for z in Z]); G = np.concatenate([z['group'] for z in Z]).astype(str); print(f'== {st} seed {s}: {len(Y)} pokes')
        for k in range(3):
            a = Y[:, k, 0] > 0; y = Y[a, k]; r = R[a]; b = np.digitize(y[:, 0], [.2, .4, .6, .8]); rel = ' '.join(f'{100 * y[b == i, 0].mean():.0f}>{100 * y[b == i, 1].mean():.0f}({(b == i).sum()})' for i in range(5) if (b == i).any())
            print(f'  question {k + 1}: asked {100 * a.mean():.0f} %, chance of yes {100 * y[:, 0].mean():.1f}, came {100 * y[:, 1].mean():.1f}; likelier reply comes {100 * np.mean((y[:, 0] > .5) == (y[:, 1] > .5)):.1f} (belief: {100 * np.maximum(y[:, 0], 1 - y[:, 0]).mean():.1f}) | gain expected {100 * (y[:, 3] - y[:, 2]).mean():.1f} found {100 * (r[:, k + 1] - r[:, k]).mean():.1f} | after yes {100 * (r[:, k + 1] - r[:, k])[y[:, 1] > .5].mean():.1f} after no {100 * (r[:, k + 1] - r[:, k])[y[:, 1] < .5].mean():.1f} | by belief: {rel}')
