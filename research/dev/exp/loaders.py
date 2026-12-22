"""loads every sealed set exactly as the scorers do, without any model: counts only"""
import sys, os, time; S = sys.argv[1]; sys.path.insert(0, S + '/r5/code'); os.environ.setdefault('KK_ROOT', S + '/r3work'); os.environ['CUDA_VISIBLE_DEVICES'] = ''; import numpy as np
w = sys.argv[2]; t = time.time()
if w == 'fbms': import fbms; L = []; I, M, K, C = fbms.load('Testset', 3, L); print(w, len(I), 'images', len(M), 'objects', len(set(C)), 'clips', 'problems', L[:4])
elif w == 'motion': import motset; I, im, M, C, K = motset.load(S, 'test'); print(w, len(I), 'pokes', len(set(K)), 'clips')
elif w == 'cocopan': import cocopan; I, im, M, C, G = cocopan.load(S, 400, use_dev=False); print(w, len(I), 'images', len(M), 'regions', len(im))
elif w in ('pin', 'pinpub'): import pin; I, im, M, C, G = pin.load('val', 400, public=w == 'pinpub'); print(w, len(I), 'images', len(M), 'labels', sorted(set(str(g).split(':')[0].split('_')[0] for g in G))[:6])
elif w == 'spelke': import official; D = official.load(S, 'all'); print(w, len(D), 'images', sum(len(d[2]) for d in D), 'segments')
else: import sets5; I, M, N = sets5.load(w, 500 if w == 'sbd' else 10 ** 9); print(w, len(I), 'images', len(M), 'objects')
print('   ', w, f'{time.time() - t:.0f}s', flush=True)
