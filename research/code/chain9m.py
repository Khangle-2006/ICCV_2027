"""chain9.py for several models at once: the frozen backbone sees every look once, all models read the same tokens. Same files as chain9.py, one per model; the numbers do not depend on which models run together.
usage: chain9m.py S SET "KIND|MODEL|TAG" ["KIND|MODEL|TAG" ...]     KIND ours: READER+STAGE2 | rule: READER@thresholds (one at most) | dec: checkpoint          env MAX FRAC RES BS CAP=256 SEALED PART=i/n"""
import sys, os, time; S, st = sys.argv[1:3]; JOBS = [a.split('|') for a in sys.argv[3:]]; part, np_ = map(int, os.environ.get('PART', '0/1').split('/')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); OUT = os.environ.get('RES', S + '/r5'); os.environ.setdefault('KK_ROOT', S + '/r3work'); mx = int(os.environ.get('MAX', 10 ** 9)); sys.argv = [sys.argv[0], S, st]
import numpy as np, torch, cv2, engine9 as e9, sets5, clicksets; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.25'))); t0 = time.time(); I, im, M, C, grp = clicksets.load(S, st, mx); im = np.asarray(im); K, Z = 56, 4; Plain = e9.Model; assert len({j[2] for j in JOBS}) == len(JOBS) and sum(j[0] == 'rule' for j in JOBS) < 2
g_ = {}; [g_.setdefault((I[im[j]].shape[:2], M[j].shape), []).append(j) for j in range(len(M))]; BS = int(os.environ.get('BS', 8)); B_ = [(ms, q[a:a + BS]) for (sh, ms), q in g_.items() for a in range(0, len(q), BS)][part::np_]             # batches are formed before the parts are cut, so that a run in parts makes the same batches
mine = np.sort(np.concatenate([js for _, js in B_])).astype(int) if B_ else np.zeros(0, int); n = len(mine); pos = {j: i for i, j in enumerate(mine)}


class Once:
    """the frozen backbone: what it has already said about a picture of this batch is not computed again"""
    def __init__(s, bb): s.bb, s.mem, s.hits = bb, [], 0

    def __call__(s, x):
        for y, o in s.mem:
            if y.shape == x.shape and torch.equal(x, y): s.hits += 1; return o
        o = s.bb(x); s.mem.append((x, o)); return o

    def __getattr__(s, k): return getattr(s.__dict__['bb'], k)


def build(kind, model):
    if kind == 'ours': return Plain(S, *model.split('+'))
    if kind == 'rule':
        import runpy; keep, runpy.run_path, sys.argv = runpy.run_path, lambda *a, **k: None, [sys.argv[0], S, model.split('@')[0], st, model.split('@')[1]]; e9.Model = Plain; import rule_one; runpy.run_path = keep; m = e9.Model(S, model.split('@')[0]); e9.Model = Plain; return m      # rule_one puts its model into engine9 and starts a scoring script, which is not wanted here
    sys.argv = [sys.argv[0], S, model, st]; import dec_one; return dec_one.DecModel(S, model)


A = []; one = None
for kind, model, tag in JOBS:
    m = build(kind, model); h = m if kind == 'dec' else m.R; sig = (type(h.bb).__name__, h.bb.name, tuple(h.bb.extra), h.bb.half); one = one or (Once(h.bb), sig); assert sig[1:] == one[1][1:], f'other backbone: {sig} {one[1]}'; h.bb = one[0]
    R = dict(T=np.zeros((n, 256, 32), np.uint8), U=np.zeros(n, np.float32), val=np.zeros(n, np.float32)); kind == 'ours' and R.update(P=np.zeros((n, Z, K), np.float32), q=np.zeros((n, Z, K), np.float32), win=np.zeros((n, Z, 4), np.float32), grid=np.zeros((n, Z, 2), np.int16), best=np.zeros(n, np.int8)); A.append((kind, tag, m, R, [None] * n))
done = 0
for ms, js in B_:
    one[0].mem.clear()
    for kind, tag, m, R, ring in A:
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
for kind, tag, m, R, ring in A:
    R.update(dict(ring=np.concatenate(ring), ps=np.array(m.ps)) if kind == 'ours' else {}); np.savez_compressed(f'{OUT}/chain_{st}_{tag}_p{part}.npz', **R, idx=mine, im=im[mine], group=np.asarray(grp)[mine], click=np.array([C[j][:2] for j in mine]))
    print(f'{st} {tag} {n} pokes | its own answer {100 * R["U"].mean():.1f}, predicted {100 * R["val"].mean():.1f} | {time.time() - t0:.0f}s' + (f' peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB' if torch.cuda.is_available() else ''), flush=True)
print(f'backbone answers used again: {one[0].hits}', flush=True)
