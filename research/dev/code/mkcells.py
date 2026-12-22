"""cells of the new motion parts, and what they contain.   usage: mkcells.py S c100 c101 ..."""
import sys, time; S = sys.argv[1]; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; import numpy as np, torch; from aug4 import cells; torch.cuda.set_per_process_memory_fraction(.2)
for p in sys.argv[2:]:
    t = time.time(); C = cells(S if p[0] == 'p' else '<LIGH_BIG>/data', p); m = C['pw'].sum(1) > 0; n = (C['pw'] > 0).sum(1)[m].float(); print(p, 'anchors', len(m), 'with motion', int(m.sum()), f'({float(m.float().mean()):.2f})', 'clips with motion', len(np.unique(C['clip'][m.numpy()])), 'moving tokens per anchor (10/50/90 %)', np.percentile(n, [10, 50, 90]).astype(int).tolist(), f'{time.time() - t:.0f}s', flush=True)
