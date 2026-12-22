import sys, cv2, numpy as np
P = sys.argv[1]; out = sys.argv[2]; n = sys.argv[3].split(','); h = 260; L = []
for f in n:
    a = cv2.imread(f'{P}/{f}.png'); a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h), interpolation=cv2.INTER_AREA); L.append(np.pad(a, ((4, 4), (4, 4), (0, 0)), constant_values=255))
k = 4; rows = [np.concatenate(L[i:i + k], 1) for i in range(0, len(L), k)]; w = max(r.shape[1] for r in rows); cv2.imwrite(out, np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]))
