"""The twelve masks of the mask-decoder control (three for each of four looks, after the same pixel step as everywhere) in the format of prop2.py, so that our belief can judge them like the masks of any other system.
usage: decprop.py S CHECKPOINT SET [part nparts]          env MAX RES FRAC BS CAP=256 SEALED        -> prop_{SET}_{CHECKPOINT}_p{part}.npz: U IoU with the truth, Q predicted IoU, A share of the image, B mask at 256 x 256, H, (SpelkeBench) F"""
import sys, os, time; S, name, st = sys.argv[1:4]; part, np_ = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); sys.argv = [sys.argv[0], S, name, st]
import numpy as np, torch, dec_one, clicksets; t0 = time.time(); dev = 'cuda'; I, im, M, C, grp = clicksets.load(S, st, mx); im = np.asarray(im); m = dec_one.DecModel(S, name); L, K = 4, m.multi; full = st.startswith('spelke_')  and st != 'spelke_dev'
g_ = {}; [g_.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j) for j in range(len(M))]; BS = int(os.environ.get('BS', 8)); B_ = [(ms, q[a:a + BS]) for (sh, ms), q in g_.items() for a in range(0, len(q), BS)][part::np_]
mine = np.sort(np.concatenate([js for _, js in B_])).astype(int); n = len(mine); pos = {j: i for i, j in enumerate(mine)}; N = L * K; done = 0
R = dict(U=np.zeros((n, N), np.float32), Q=np.zeros((n, N), np.float32), A=np.zeros((n, N), np.float32), B=np.zeros((n, N, 256, 32), np.uint8), H=np.full((n, 2), 256, np.float32))
if full: R['F'] = np.zeros((n, N, 256, 32), np.uint8)
for ms, js in B_:
    with torch.no_grad():
        s = m.start(I, im[js], [[C[j]] for j in js]); B = len(js); q = torch.sigmoid(m.values(s)).reshape(B, N).cpu().numpy(); t = torch.from_numpy(np.stack([np.ascontiguousarray(M[j]) for j in js])).to(dev); ok, t = t != -1, t == 1
        for c in range(N):
            pot, W = m.pixels(s, torch.full((B,), c // K), torch.full((B,), c % K)); X = m.host.to_frame(pot, W, *ms) > 0; u = ((X & t & ok).sum((1, 2)) / ((X | t) & ok).sum((1, 2)).clamp_min(1)).cpu().numpy(); a = X.float().mean((1, 2)).cpu().numpy()
            b = np.packbits((torch.nn.functional.interpolate(X[:, None].float(), (256, 256), mode='area')[:, 0] > .5).cpu().numpy(), axis=-1)
            for x, j in enumerate(js):
                i = pos[j]; R['U'][i, c], R['A'][i, c], R['Q'][i, c], R['B'][i, c] = u[x], a[x], q[x, c], b[x]
                if full: R['F'][i, c] = np.packbits(X[x].cpu().numpy(), axis=-1)
    done += B
    if done // 200 != (done - B) // 200: print(f'   {done}/{n} {time.time() - t0:.0f}s', flush=True)
np.savez_compressed(f'{OUT}/prop_{st}_{name}_p{part}.npz', **R, idx=mine, im=im[mine], group=np.asarray(grp)[mine], click=np.array([C[j][:2] for j in mine])); U, Q = R['U'], R['Q']
print(f'{st} {name} {n} pokes | own choice {100 * U[np.arange(n), Q.argmax(1)].mean():.1f} best of {N} {100 * U.max(1).mean():.1f} | {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB', flush=True)
