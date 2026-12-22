"""Does LIGH.judge in the released file give the same expected IoU for the masks of another system as the research code (pick9.py)?   agree_choose.py S SET MODEL EVERY   (practice sets only)"""
import sys, os, glob, time, numpy as np; S, st, model, every = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ.setdefault('KK_ROOT', S + '/r3work'); sys.path.insert(0, S + '/r5/code'); sys.argv = [sys.argv[0], S, st]
import torch, clicksets; torch.set_num_threads(int(os.environ.get('THREADS', 4))); sys.path.insert(0, '<ROOT>/code'); import ligh; assert ligh.__file__.startswith('<ROOT>')
net = ligh.LIGH.load('<ROOT>/weights/ligh_s0.pt', glob.glob('<LIGH_BIG>/weights/*small_plus*')[0] if not os.environ.get('BB') else os.environ['BB'], device='cpu')
P = S + '/r5/exp/prop/'; v = np.load(f'{P}value_{st}_{model}_final_s0.npz'); V = dict(zip(v['idx'].tolist(), v['V'])); I, im, M, C, g = clicksets.load(S, st, int(os.environ.get('MAX', 400))); f = np.load(f'{P}prop_{st}_{model}_p0.npz', allow_pickle=True); d = []; same = 0; n = 0; t0 = time.time()
for i in range(0, len(f['idx']), every):
    j = int(f['idx'][i]); h, w = (int(round(float(x))) for x in f['H'][i]); assert np.allclose(f['H'][i], (h, w)), f['H'][i]; B = np.unpackbits(f['B'][i], axis=-1)[:, :h, :w]; c = f['click'][i]; s = net.look(np.asarray(I[im[j]]), (float(c[0]), float(c[1]))); a = s.judge(B); b = V[j][:len(a)]; d.append(np.abs(a - b).max()); same += int(a.argmax() == b.argmax()); n += 1
    print(j, np.round(a, 4), np.round(b, 4), f'{time.time() - t0:.0f}s', flush=True)
print(f'{st} {model}: {n} pokes, largest difference {max(d):.4f}, mean {np.mean(d):.5f}, same choice {same}')
