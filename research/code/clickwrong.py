"""A click after an answer also says that this answer was wrong, and in which direction: a positive click means that something is missing, a negative one that there is too much. Does LIGH gain when its
belief over the stops hears this? No training: the stops that contradict a click keep only the weight D of their belief, as after a reply. Development sets only (the test sets were scored before).
rule 'now': the locked method; 'side': stops on the wrong side of the size of the rejected answer are doubted; 'far': also those within a factor .9 of it; 'last': like side, but only the last click counts.
usage: clickwrong.py S READER STAGE2 SET N CLICKS RULE[:D],...     env TOKEN=1: regions of tokens, without the pixel step; PART=i/n"""
import sys, os, time; S, rd, s2, st, n, nc, rules = sys.argv[1:8]; n, nc = int(n), int(nc); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('KK_ROOT', S + '/r3work'); import numpy as np, torch, engine9 as e9, sets5, looks; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.15'))); dev = 'cuda'; tok = os.environ.get('TOKEN', '1') == '1'


class Told(e9.Model):
    rule, d = 'now', .1

    @torch.no_grad()
    def click(s, st, new):
        if st.get('shown') is not None and s.rule != 'now': st.setdefault('told', []).append((st['shown'].clone(), torch.tensor([0 if c is None else (1 if c[2] else -1) for c in new], device=dev)))
        super().click(st, new)

    @torch.no_grad()
    def answer(s, st, size, token=False, seen=None, more=None):
        g_ = s.read(st); v, ks, zo = s.values(st, g_, seen); B, L, K = v.shape; a = (ks.double() / zo[:, None].double() ** 2)[None]
        if st.get('told'):
            q = torch.where(v > -1e3, torch.sigmoid(v.float()), torch.zeros_like(v)); p, Lam = e9.belief(q, ks); keep = torch.ones_like(p); T = st['told'][-1:] if s.rule == 'last' else st['told']
            for was, sg in T:
                w = was[:, None, None]; m = .9 if s.rule == 'far' else 1.; ok = torch.where(sg[:, None, None] > 0, a * m > w if m < 1 else a >= w, a < w * m if m < 1 else a <= w) | (sg == 0)[:, None, None]; keep = keep * torch.where(ok, 1 - s.d, s.d)
            v = torch.where(v > -1e3, torch.einsum('blk,lkm->blm', p * keep, Lam).clamp(1e-6, 1 - 1e-6).logit(), v)
        b = v.reshape(B, -1).argmax(1); l, k = b // K, b % K; st['shown'] = a[0][l, k]; pot, W = s.pixels(st, g_, l, k, token); return s.to_frame(pot, W, *size), dict(value=None)


imgs, im, cen, masks, grp, g0 = looks.base(S, st); sel = np.sort(np.random.default_rng(5).permutation(len(im))[:n]); i_, n_ = map(int, os.environ.get('PART', '0/1').split('/')); sel = sel[i_::n_]; M = [(np.asarray(masks(j)[0]) > 0).astype(np.int8) for j in sel]; I = [imgs[im[j]] for j in sel]; m = Told(S, rd, s2); out = {}
rs = rules.split(','); out = {r: np.zeros((len(M), nc), np.float32) for r in rs}; t0 = time.time(); T = {}
for js in e9.batches(I, range(len(M)), m.ps, bs=12):
    sh = M[js[0]].shape; js = np.array([j for j in js if M[j].shape == sh]); first = [sets5.Clicker(M[j]).next(np.zeros(sh, bool)) for j in js]; s0 = m.start(I, js, [[e9.frac(c, sh)] for c in first]); m.read(s0); m.looks(s0, s0['rd'][1])
    for r in rs:                                                                                   # every rule goes its own way from the same first click; the looks are shared
        t1 = time.time(); m.rule, m.d = r.split(':')[0], float((r.split(':') + ['.1'])[1]); z = m.fork(s0); ck = [sets5.Clicker(M[j]) for j in js]; [c.next(np.zeros(sh, bool)) for c in ck]
        for k in range(nc):
            if k: m.click(z, [e9.frac(c.next(p), sh) for c, p in zip(ck, pred)])
            pred = list(m.answer(z, sh, token=tok)[0].cpu().numpy()); out[r][js, k] = [sets5.iou(p, M[j]) for p, j in zip(pred, js)]
        T[r] = T.get(r, 0) + time.time() - t1
for r, c in out.items(): print(f'{st} {r:9s} N {len(c)} IoU', ' '.join(f'{100 * v:.1f}' for v in c.mean(0)), '| clicks to .80 .85 .90:', ' '.join(f'{np.mean([sets5.noc(q, t, nc) for q in c]):.2f}' for t in (.8, .85, .9)), f'| {T[r]:.0f}s of {time.time() - t0:.0f}s', flush=True)
np.savez(f'{S}/r5/exp/clickwrong_{st}_{s2}_{"tok" if tok else "pix"}' + (f'_p{i_}' if n_ > 1 else '') + '.npz', sel=sel, **{k.replace(':', '_'): v for k, v in out.items()})
