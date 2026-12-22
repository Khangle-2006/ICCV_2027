import sys, os; S = sys.argv[1]; os.environ['KK_ROOT'] = S + '/r3work'; sys.path[:0] = [S + '/r5/code', '<ROUND4>/research']; import numpy as np, collections
import torch; torch.cuda.is_available = lambda: False
import looks
for st in ('spelke_dev', 'coco_dev', 'davis_train'):
    I = looks.base(S, st)[0]; c = collections.Counter(max(x.shape[:2]) for x in I); print(st, len(I), 'longer side', c.most_common(4), 'min', min(c), 'max', max(c))
