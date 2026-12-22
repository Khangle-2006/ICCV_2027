"""How much image detail should the network see? The dev images are cut down to a longer side of D * zoom ** G pixels before the looks are made (0: full detail);
reader and cross-look layers stay as they are.   usage: cap9.py S READER STAGE2 D[:G],D[:G],... [sets]"""
import sys, os; S, rd, s2, caps = sys.argv[1:5]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); _a = sys.argv; sys.argv = [_a[0], S, 'x', '0', 'x']; import numpy as np, torch, stage9, reader9; sys.argv = _a; from engine9 import load_across; torch.set_grad_enabled(False)
R = reader9.Read(S, rd); net = load_across(S, f'{stage9.OUT}/{s2}.pt') if s2 != 'none' else None
for c in caps.split(','):
    os.environ['CAP'], os.environ['CAPG'] = (c.split(':') + ['0'])[:2]; o = []; J = []
    for st in (_a[5].split(',') if len(_a) > 5 else stage9.DEV):
        d = stage9.dev_readings(R, st); n = len(d['q']); i = d['iou'][:, :, 0]; one = i[:, 0].gather(1, d['q'][:, 0].float().argmax(-1, keepdim=True)).mean().item(); qq = (d['q'].float() - 100 * (d['w'][..., -1] > 0)).reshape(n, -1).argmax(1); sep = i.reshape(n, -1).gather(1, qq[:, None]).mean().item(); joint = stage9.evaluate(net, {st: d})[st] if net else [0]; J.append(joint[0]); o.append(f'{st} one {100 * one:.1f} separate {100 * sep:.1f} joint ' + '/'.join(f'{100 * x:.1f}' for x in joint) + f' best {100 * i.amax((1, 2)).mean().item():.1f}')
    print(f'{rd} longer side {c:>7s} mean {100 * np.mean(J):.2f} |', ' | '.join(o), flush=True)
