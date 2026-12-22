"""What a model believes about ONE click, kept on disk: for every look the window, the chain of nested regions (the ring of every token) and the belief over its stops, and the plain answer. No truth is used except to note the IoU of the plain answer.
With these files every question "how much of THAT mask moves with the point?" (pick9.py, masks of other systems) and the belief test are answered afterwards, without running the network again.
usage: chain9.py S KIND MODEL SET [part nparts]     KIND ours: MODEL = READER+STAGE2 | rule: MODEL = READER@threshold | dec: MODEL = checkpoint (both only give an answer)          env MAX FRAC RES TAG BS CAP=256 SEALED
stores per poke: T answer at 256 x 256 over the whole image (bits), U its IoU with the truth (full size), val its value; ours also P belief (looks x stops), q values, win (y x H W), grid (tokens down, across), best (trusted look), and ring: the stop at which every
token of every look joins (uint8, 255 never), one after the other for poke 0 look 0, poke 0 look 1, ..."""
import sys, os, time; S, kind, model, st = sys.argv[1:5]; part, np_ = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); sys.argv = [sys.argv[0], S, st]
import numpy as np, torch, cv2, engine9 as e9, sets5, clicksets; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.25'))); t0 = time.time(); I, im, M, C, grp = clicksets.load(S, st, mx); im = np.asarray(im); mine = np.arange(len(M))[part::np_]; n = len(mine); K = 56
if kind == 'ours': m = e9.Model(S, *model.split('+'))
elif kind == 'rule': import runpy; _run, runpy.run_path, sys.argv = runpy.run_path, lambda *a, **k: None, [sys.argv[0], S, model.split('@')[0], st, model.split('@')[1]]; import rule_one; runpy.run_path = _run; m = e9.Model(S, model.split('@')[0])                # rule_one puts its model into engine9 and starts a scoring script, which is not wanted here
else: sys.argv = [sys.argv[0], S, model, st]; import dec_one; m = dec_one.DecModel(S, model)
Z = 4; R = dict(T=np.zeros((n, 256, 32), np.uint8), U=np.zeros(n, np.float32), val=np.zeros(n, np.float32)); ring = [None] * n
if kind == 'ours': R.update(P=np.zeros((n, Z, K), np.float32), q=np.zeros((n, Z, K), np.float32), win=np.zeros((n, Z, 4), np.float32), grid=np.zeros((n, Z, 2), np.int16), best=np.zeros(n, np.int8))
pos = {j: i for i, j in enumerate(mine)}; g_ = {}; done = 0; BS = int(os.environ.get('BS', 8)); [g_.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j) for j in mine]
for (sh, ms), q in g_.items():
    for a in range(0, len(q), BS):
        js = q[a:a + BS]
        with torch.no_grad():
            s = m.start(I, im[js], [[C[j]] for j in js]); T, o = m.answer(s, ms); T = T.cpu().numpy()
            if kind == 'ours': rd = m.read(s); v, ks, zo = m.values(s, rd); qv = torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)); p, _ = e9.belief(qv, ks); best = qv.amax(2).argmax(1).cpu().numpy(); p, qv = p.float().cpu().numpy(), qv.cpu().numpy(); sh_ = [r['shell'].cpu().numpy() for r in rd]
        for b, j in enumerate(js):
            i = pos[j]; R['U'][i] = sets5.iou(T[b] > 0, M[j]); R['val'][i] = float(o['value'][b]); R['T'][i] = np.packbits(cv2.resize((T[b] > 0).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA if max(ms) > 256 else cv2.INTER_LINEAR) > .5, axis=-1)
            if kind == 'ours':
                R['P'][i], R['q'][i], R['best'][i] = p[b], qv[b], best[b]; row = []
                for l, L in enumerate(s['L']): R['win'][i, l] = L['w'][b][:4]; R['grid'][i, l] = L['th'], L['tw']; k = sh_[l][b].reshape(-1).astype(int); row.append(np.where((k >= 0) & (k < K), k, 255).astype(np.uint8))
                ring[i] = np.concatenate(row)
        done += len(js)
        if done // 200 != (done - len(js)) // 200: print(f'   {done}/{n} {time.time() - t0:.0f}s', flush=True)
tag = os.environ.get('TAG', model); R.update(dict(ring=np.concatenate(ring), ps=np.array(m.ps)) if kind == 'ours' else {}); np.savez_compressed(f'{OUT}/chain_{st}_{tag}_p{part}.npz', **R, idx=mine, im=im[mine], group=np.asarray(grp)[mine], click=np.array([C[j][:2] for j in mine]))
print(f'{st} {tag} {n} pokes | its own answer {100 * R["U"].mean():.1f}, predicted {100 * R["val"].mean():.1f} | {time.time() - t0:.0f}s' + (f' peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB' if torch.cuda.is_available() else ''), flush=True)
