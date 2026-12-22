"""Where does a training step of stage 1 spend its time? (one variant, few steps; the GPU is shared, so only the shares count)"""
import sys, os, time; S = sys.argv[1]; code = open(S + '/r5/code/train9.py').read(); cut = code.index('for st in range(a.steps):'); sys.argv = ['train9.py', S, 'prof:extra=1,clicks=3', '--backbone', 'dinov3_sp', '--extra', '5+8', '--beta', '25', '--frac', '.2', '--data', 'p0', '--steps', '8']
src = code[:cut] + '''
import torch.profiler as tp
def one(st):
    with tp.record_function("DATA"): (tok, y, v, pw, tid, _) = D.batch(a.bs, a.mosaic, a.zmax, a.zmin); u, f = tok; has = (pw.sum(1) > 0).float(); pk = torch.multinomial(pw + 1e-12, a.P, replacement=True)
    with torch.no_grad(), tp.record_function("EVID"): llr, on = gh.evidence(y, v, pk); llr = torch.where(tid[:, None] == tid.gather(1, pk)[..., None], llr, torch.full_like(llr, -6.0)); llr = gh.connect(llr, pk, 32, 32); w0 = on.float() * has[:, None]
    with tp.record_function("STEP"): V[0].step(u, f, pk, llr, w0, st)
def wrap(o, n, tag):
    g = getattr(o, n)
    def h(*q, **k):
        with tp.record_function(tag): r = g(*q, **k)
        torch.cuda.synchronize(); return r
    setattr(o, n, h)
wrap(sys.modules['__main__'] if False else n9.Grown, '__init__', 'GROWN'); wrap(n9.Grown, 'curves', 'CURVES'); wrap(gh, 'prefix_iou', 'IOU'); wrap(nets4, 'order_loss', 'ORDER'); wrap(n9, 'green', 'GREEN'); wrap(n9, 'superpose', 'SUPER'); wrap(n9.Springs, 'forward', 'SPRINGS'); wrap(n9.Reader, 'forward', 'READER'); wrap(torch.Tensor, 'backward', 'BACKWARD')
g0 = globals(); _mc = more_clicks
def mc(*q):
    with tp.record_function("CLICKS"): r = _mc(*q)
    torch.cuda.synchronize(); return r
g0['more_clicks'] = mc
for st in range(3): one(7)
with tp.profile(activities=[tp.ProfilerActivity.CPU, tp.ProfilerActivity.CUDA]) as p:
    for st in range(4): one(7)
    torch.cuda.synchronize()
ev = p.key_averages(); tags = ('DATA', 'EVID', 'STEP', 'GROWN', 'CURVES', 'IOU', 'ORDER', 'GREEN', 'SUPER', 'SPRINGS', 'READER', 'BACKWARD', 'CLICKS')
print('per step, ms: wall clock (cpu_time_total) / device time'); [print(f'{e.key:10s} calls {e.count / 4:5.1f}  wall {e.cpu_time_total / 4000:8.1f}  device {e.cuda_time_total / 4000:8.1f}') for e in ev if e.key in tags]
print(ev.table(sort_by='self_cuda_time_total', row_limit=22, max_name_column_width=44))
'''
exec(compile(src, 'prof', 'exec'))
