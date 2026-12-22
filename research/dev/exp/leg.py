"""adds the curve 'how well a chain holds a thing of n tokens' to second stages that were trained before it was saved:  leg.py S READINGS STAGE2..."""
import sys, os; S, rd = sys.argv[1:3]; sys.path.insert(0, S + '/r5/code'); import torch; from engine9 import legible, holds
O = '<LIGH_BIG>/out'; D = torch.load(f'{O}/{rd}.pt', map_location='cpu', weights_only=False); c = legible(D['tok'], D['iou'].float().amax(2)); print([round(100 * float(x), 1) for x in c], 'at 1, 2, 16, 200, 900 tokens:', [round(100 * float(x), 1) for x in holds(c, torch.tensor([1., 2., 16., 200., 900.]))])
for n in sys.argv[3:]: p = f'{O}/{n}.pt'; f = torch.load(p, map_location='cpu', weights_only=False); f['legible'] = c.tolist(); torch.save(f, p + '.new'); os.replace(p + '.new', p); print('added to', n)
