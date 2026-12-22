"""Which frozen features group things? Untrained springs on every backbone: mean IoU of the best region over the four looks, for several beta.
usage: screen.py S BACKBONE [sets]"""
import sys, time; S, name = sys.argv[1:3]; sys.path.insert(0, S + '/r5/code'); import numpy as np, torch, backbones, dev9, gh; torch.cuda.set_per_process_memory_fraction(.3); dev = 'cuda'; t0 = time.time()
bb = backbones.Tokens(S, name).to(dev); sets = (sys.argv[3] if len(sys.argv) > 3 else 'spelke_dev,davis_train').split(',')
for st in sets:
    D = dev9.Dev(S, st, mx=320); cs = []; BE = None; out = None
    for l in range(4):
        def fn(u, f, g1, g2, pk, ed, cov, ix, tot):
            global BE, out; g = gh.geom(g1, g2, 2.0, dev)
            if BE is None: a, b = g['e8']; m = 1 - (u[:, a] * u[:, b]).sum(-1); r = 1 - u[:, torch.randperm(g1 * g2, device=dev)].mul(u).sum(-1); cs.append((float(m.median()), float(m.mean()), float(r.median()))); BE = [round(.5 * k / cs[0][1], 1) for k in (2, 4, 8, 16, 32)]; out = np.zeros((D.n, 4, len(BE)), np.float32)
            for i, be in enumerate(BE): gr = gh.Growth(u, g1, g2, pk, beta=be, rho=.01, pad=True); it = gr.prefix(cov[:, :, 0]); v = (it / (gr.ks + tot[:, :, :1] - it)).amax(-1); ok = ix >= 0; out[ix[ok].cpu().numpy(), l, i] = v[ok].cpu().numpy()
        D.run(l, bb, fn)
    print(name, st, '1-cos neighbours median/mean, random median', np.round(cs[0], 3), '| beta', BE, '| best of 4 looks', out.max(1).mean(0).round(4).tolist(), '| zoom 1', out[:, 0].mean(0).round(4).tolist(), f'{time.time() - t0:.0f}s', flush=True)
