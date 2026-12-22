"""checks: gradient of the solve, the several-click response against a direct solve with held tokens, one click = the old response"""
import sys; sys.path.insert(0, sys.argv[1] + '/r5/code'); import torch, nets9 as n9, gh; torch.manual_seed(0)
N, B = 40, 2; pos = gh.grid_pos(5, 8, 'cpu'); D = torch.cdist(pos, pos)
def W_(t): w = torch.exp(-D[None] ** 2 / 4 + (t + t.transpose(1, 2)) / 2) * (1 - torch.eye(N)); return w
t = torch.randn(B, N, N, dtype=torch.double).requires_grad_(); rho = torch.full((B, N), .02, dtype=torch.double); idx = torch.tensor([[[3, 20, 37], [11, 5, 5]], [[0, 39, 17], [8, 30, 2]]]); sg = torch.tensor([[[1, 0, 1], [1, 0, 0]], [[1, 1, 0], [1, 0, 1]]]).float(); va = torch.tensor([[[1, 1, 1], [1, 1, 0]], [[1, 1, 1], [1, 0, 0]]]).bool()
print('gradcheck of the solve', torch.autograd.gradcheck(lambda t: n9.Solve.apply(n9.system(W_(t), rho), torch.eye(N, dtype=torch.double)[None, :, :3].repeat(B, 1, 1)), (t,), atol=1e-5, rtol=1e-3, nondet_tol=1e-9))
W = W_(t).detach().float(); R = n9.respond_clicks(W, rho, idx, sg, va, None); e = 0
for b in range(B):
    for p in range(2):
        A = n9.system(W[b:b + 1], rho[b:b + 1])[0]; c = [(int(i), float(s)) for i, s, v in zip(idx[b, p], sg[b, p], va[b, p]) if v]; free = [i for i in range(N) if i not in [q[0] for q in c]]; x = torch.zeros(N, dtype=torch.double)
        for i, s in c: x[i] = s
        rhs = -A[free][:, [q[0] for q in c]] @ torch.tensor([q[1] for q in c], dtype=torch.double); x[free] = torch.linalg.solve(A[free][:, free], rhs); e = max(e, float((x.float() - R[b, p]).abs().max()))
print('several clicks against the direct solve: largest difference', e); print('one click against gh.respond:', float((gh.respond(W, idx[:, :, 0], rho) - n9.respond(W, rho, idx[:, :, 0])).abs().max()))
g = n9.Grown(torch.randn(B, N, 16), 5, 8, idx[:, :, 0], W, R, idx=idx, sign=sg, valid=va); print('positive clicks first:', g.order[0, 0, :2].tolist(), 'negative last:', g.order[0, 0, -1].item(), g.ks.tolist()[:8])
# region loss = e' K^-1 e
ks = torch.tensor([1, 2, 3, 5, 9, 14, 14]); lv = n9.live_stops(ks); K = torch.minimum(ks[:, None], ks[None]).double() / torch.maximum(ks[:, None], ks[None]); q, i = torch.randn(7, dtype=torch.double), torch.rand(7, dtype=torch.double); i[-1], q[-1] = i[-2], q[-2]; e = (torch.sigmoid(q) - i)[:6]; print('region loss', float(n9.region_loss(q, i, ks, lv)), 'direct', float(e @ torch.linalg.solve(K[:6, :6], e)))
# superposition: response to the positive clicks held at 1, minus half of the response to the negative clicks held at 1
R2 = n9.respond_clicks(W, rho, idx, sg, va); p, n = va & (sg > 0), va & (sg < .5); a = n9.respond_clicks(W, rho, idx, p.float(), p, None); b = n9.respond_clicks(W, rho, idx, n.float(), n, None); ex = torch.where(n.any(-1, keepdim=True), (a - .5 * b), a); print('superposition, where positive:', float(((R2 - ex).abs() * (ex > 0)).max()), '; the rest pushed last:', bool((R2[ex <= 0] < 1e-6).all()))
