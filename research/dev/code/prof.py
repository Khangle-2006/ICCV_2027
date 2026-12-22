import sys, time; S, bbn = sys.argv[1:3]; sys.path.insert(0, S + '/r5/code'); import torch, aug9, backbones, nets9 as n9, nets4, gh; torch.cuda.set_per_process_memory_fraction(.5); dev='cuda'
bb = backbones.Tokens(S, bbn).to(dev); D = aug9.Aug(S, ['p0'], bb=bb); order = n9.Springs(d=128, trunk=2, din=bb.din).to(dev); halt = n9.Reader(d=128, trunk=2, layers=3, din=bb.din, content=True, causal=True, jepa=0, latin=False).to(dev)
def T(f, n=6):
    for _ in range(2): f()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n): r = f()
    torch.cuda.synchronize(); return round((time.time() - t) / n * 1000), r
x = torch.rand(12, 3, 32 * bb.ps, 32 * bb.ps, device=dev); t, (u, f) = T(lambda: bb(x)); print('tokens of 12 images', t, 'ms'); t, b = T(lambda: D.batch(12)); print('whole batch', t); (u, f), y, v, pw, tid, _ = b; pk = torch.multinomial(pw + 1e-12, 8, replacement=True)
t, (W, rho, pen) = T(lambda: order(u, 32, 32, f=f)); print('springs', t); W, rho = W.detach().requires_grad_(), rho.detach().requires_grad_(); t, R = T(lambda: n9.respond(W, rho, pk)); print('solve', t); t, _ = T(lambda: torch.autograd.grad(n9.respond(W, rho, pk).sum(), [W, rho])); print('solve + gradient', t)
t, gr = T(lambda: n9.Grown(u, 32, 32, pk, W.detach(), R.detach(), f=f)); print('sort', t); t, c = T(gr.curves); print('curves', t); t, q = T(lambda: halt(gr, cur=c)); print('reader', t); t, _ = T(lambda: halt(gr, cur=c)[0].sum().backward()); print('reader + gradient', t); t, _ = T(lambda: gh.connect(gh.evidence(y, v, pk)[0], pk, 32, 32)); print('evidence', t)
