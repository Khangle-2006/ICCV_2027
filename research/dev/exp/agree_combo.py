"""Does LIGH.choose(masks, confidence, a, g) in the released file pick the same mask as the rule with three cues of the research code (pick_combo.py, V Q^a A^g)?
agree_combo.py S SET MODEL EVERY A G      (practice sets only; first three masks, as in pick_combo.py)"""
import sys, os, glob, time, numpy as np; S, st, model, every, A_, G_ = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]); os.environ['CUDA_VISIBLE_DEVICES'] = ''; os.environ.setdefault('KK_ROOT', S + '/r3work'); sys.path.insert(0, S + '/r5/code'); sys.argv = [sys.argv[0], S, st]
import torch, clicksets; torch.set_num_threads(int(os.environ.get('THREADS', 4))); sys.path.insert(0, '<ROOT>/code'); import ligh; assert ligh.__file__.startswith('<ROOT>')
net = ligh.LIGH.load('<ROOT>/weights/ligh_s0.pt', '<LIGH_BIG>/weights/dinov3_vitsplus16.safetensors', device='cpu')
P = S + '/r5/exp/prop/'; v = np.load(f'{P}value_{st}_{model}_final_s0.npz'); V = dict(zip(v['idx'].tolist(), v['V'])); I, im, M, C, g = clicksets.load(S, st, int(os.environ.get('MAX', 400))); f = np.load(f'{P}prop_{st}_{model}_p0.npz', allow_pickle=True); same = n = 0; da = []; t0 = time.time()
for i in range(0, len(f['idx']), every):
    j = int(f['idx'][i]); h, w = (int(round(float(x))) for x in f['H'][i]); B = np.unpackbits(f['B'][i], axis=-1)[:3, :h, :w]; c = f['click'][i]; s = net.look(np.asarray(I[im[j]]), (float(c[0]), float(c[1])))
    q, a = f['Q'][i][:3].astype(float), f['A'][i][:3].astype(float); da.append(np.abs(B.reshape(3, -1).mean(1) - a).max())
    r = int(s.choose(B, q, A_, G_)); t = int(np.argmax(np.log(np.clip(V[j][:3], 1e-6, None)) + A_ * np.log(np.clip(q, 1e-6, 1)) + G_ * np.log(np.clip(a, 1e-6, 1)))); same += r == t; n += 1
    if r != t: x = s.judge(B); print('differs', j, 'release V', np.round(x, 4), 'research V', np.round(V[j][:3], 4), 'Q', np.round(q, 4), 'area', np.round(B.reshape(3, -1).mean(1), 4), np.round(a, 4), flush=True)
print(f'{st} {model}: same choice in {same} of {n} pokes; largest difference of area {max(da):.4f}; {time.time() - t0:.0f}s')
