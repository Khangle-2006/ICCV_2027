"""Why springs? Regions that grow from the poke in different orders, one look, development sets: IoU of the best of all cuts of an order, and of one common threshold chosen for the three sets.
similarity: cosine with the poked token; connected: the part of {cosine > c} that hangs together with the poke; one step: the spring from the poke alone; springs: response of the whole system, untrained and trained.
usage: order9.py S READER [pokes per set] [OUT.json]      env CAP, MAXP"""
import sys, os, json; S, nm = sys.argv[1:3]; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 300; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, torch, torch.nn.functional as F, dev9, nets9 as n9, reader9, gh; dev = 'cuda'; torch.cuda.set_per_process_memory_fraction(.3); torch.set_grad_enabled(False)
rd = reader9.Read(S, nm); beta = rd.order.beta if hasattr(rd.order, 'beta') else 25.; beta = float(rd.a.get('beta', 25.)); sets = ('spelke_dev', 'coco_dev', 'davis_train'); O = ('similarity', 'similarity, connected', 'one step', 'springs', 'trained springs'); lin = lambda a, b: torch.linspace(a, b, 161, device=dev); C = [lin(0, 1), lin(0, 1), lin(-16, 0), lin(-7, 0), lin(-7, 0)]; best = np.zeros((5, 3)); V = np.zeros((5, 3, 161)); P = {}


def connected(c, pk, g1, g2):
    """c: B,P,N -> the largest level at which the token still hangs together with the poke (4 neighbours)"""
    B, Q, N = c.shape; a = c.reshape(B * Q, 1, g1, g2); s = torch.full_like(a, -2.).reshape(B * Q, N).scatter_(1, pk.reshape(-1, 1), 1.).reshape_as(a)
    for _ in range(4 * (g1 + g2)):
        n = torch.maximum(torch.maximum(F.pad(s, (0, 0, 1, 0), value=-2.)[:, :, :-1], F.pad(s, (0, 0, 0, 1), value=-2.)[:, :, 1:]), torch.maximum(F.pad(s, (1, 0), value=-2.)[..., :-1], F.pad(s, (0, 1), value=-2.)[..., 1:])); t = torch.maximum(s, torch.minimum(a, n))
        if torch.equal(t, s): break
        s = t
    return s.reshape(B, Q, N)


for i, st in enumerate(sets):
    E = dev9.Dev(S, st, zooms=(1.,), mx=mx); top, I = torch.zeros(5, E.n, device=dev), torch.zeros(5, E.n, 161, device=dev)
    def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
        B, Q = pk.shape; u, f = u.float(), f.float(); c = u @ u.transpose(1, 2); G = gh.geom(g1, g2, 2., dev)['G']; ok = ix >= 0; row = lambda M: M.gather(1, pk[..., None].expand(-1, -1, M.shape[-1])); W = torch.exp(beta * (c - 1)) * G; w, rho, _ = rd.springs(u, f, g1, g2); s = row(c)
        T = [s, connected(s, pk, g1, g2), row(W).clamp_min(1e-12).log().scatter(2, pk[..., None], 1.), n9.respond(W, torch.full(u.shape[:2], .01, device=dev), pk).log(), n9.respond(w, rho, pk).log()]; m = cov[:, :, 0]; k = torch.arange(1, u.shape[1] + 1, device=dev)
        for j, t in enumerate(T):
            o = t.argsort(-1, descending=True); it = m.gather(2, o).cumsum(-1); top[j, ix[ok]] = (it / (k + tot[:, :, :1] - it)).amax(-1)[ok]; M = (t[:, :, None] > C[j][None, None, :, None]).float(); it = torch.einsum('bpkn,bpn->bpk', M, m); I[j, ix[ok]] = (it / (M.sum(-1) + tot[:, :, :1] - it))[ok]
    E.run(0, rd.bb, fn, bs=4, P=6); best[:, i] = 100 * top.mean(1).cpu().numpy(); V[:, i] = 100 * I.mean(1).cpu().numpy(); P[st] = top.cpu().numpy(); print(st, E.n, 'best cut', dict(zip(O, best[:, i].round(1))), flush=True)
R = {}
for j, o in enumerate(O): k = V[j].mean(0).argmax(); R[o] = dict(best=best[j].tolist(), one=V[j, :, k].tolist(), threshold=float(C[j][k])); print(f'{o:24s} best cut', ' '.join(f'{v:.1f}' for v in best[j]), f'mean {best[j].mean():.1f} | one threshold {float(C[j][k]):.2f}:', ' '.join(f'{v:.1f}' for v in V[j, :, k]), f'mean {V[j, :, k].mean():.1f}', flush=True)
if len(sys.argv) > 4: json.dump(dict(sets=sets, n=mx, orders=R), open(sys.argv[4], 'w'), indent=1)
