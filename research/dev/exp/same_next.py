"""old release against the next one: same masks and values for clicks, questions, replies and other answers; and the new behaviour (no network after a reply, a second reply replaces the first)"""
import sys, importlib.util, numpy as np, torch; S = '<WORK>'; sys.path.insert(0, S + '/r5/code'); torch.set_num_threads(4)
def load(p, n): s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
a, b = load('<ROOT>/code/ligh.py', 'ligh_old'), load(S + '/r5/exp/ligh_next.py', 'ligh_new'); W, B = S + '/r5/exp/test_belief.pt', '<LIGH_BIG>/weights/dinov3_vitsplus16.safetensors'; A, N = a.LIGH.load(W, B, 'cpu'), b.LIGH.load(W, B, 'cpu')
import official, cv2; D = official.load(S, 'dev', 12); bad = 0
for k, img, seg, cen in D[3:6]:
    h, w = img.shape[:2]; f = 480 / max(h, w); img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA); xy = (.5, .55); s, t = A.look(img, xy), N.look(img, xy); runs = [0]; real = N.across.forward
    def count(*q, **z): runs[0] += 1; return real(*q, **z)
    N.across.forward = count
    for j, yes in enumerate((True, False, True)):
        x, y = s.answer(), t.answer(); bad += int((x.mask != y.mask).sum()) + (abs(x.value - y.value) > 1e-6); p, q = s.ask(), t.ask(); bad += p.xy != q.xy; s.reply(p, yes); t.reply(q, yes)
    for x, y in zip(s.alternatives(3), t.alternatives(3)): bad += int((x.mask != y.mask).sum())
    print(k, 'differences so far', bad, '| network runs after the first answer', runs[0], flush=True); s.click((.3, .4), False); t.click((.3, .4), False); x, y = s.answer(), t.answer(); bad += int((x.mask != y.mask).sum()); n = len(t.replies); t.reply((.5, .5), True).reply((.5, .5), False); print('  after a click', bad, '| replies', n, '->', len(t.replies), 'last word', t.held[-1][2], flush=True); N.across.forward = real
