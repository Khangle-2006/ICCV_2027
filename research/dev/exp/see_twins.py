"""look at the pasted copies"""
import sys; S = sys.argv[1]; sys.path.insert(0, S + '/r5/code'); import numpy as np, torch, cv2, aug9, math; import gh; from twins import twins
class Bare: ps = 16
torch.manual_seed(3); dev = sys.argv[2]; D = aug9.Aug(S, ['p0'], dev=dev, bb=Bare()); j = D.mov[torch.randint(0, len(D.mov), (10,))]; I, m, V, p = D.window(j, 32, torch.exp(torch.rand(10, device=dev) * math.log(2.5))); t = torch.zeros(10, 32, 32, device=dev); J, m2, V2, p2, t2 = twins(I, m, V, p, t, p=1.); out = []
for i in range(10):
    a, b = [(x[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8).copy() for x in (I, J)]; q = (t2[i] > 0).cpu().numpy().astype(np.uint8).repeat(16, 0).repeat(16, 1); c, _ = cv2.findContours(q, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); e = b.copy(); cv2.drawContours(e, c, -1, (255, 120, 0), 2); w = (p2[i] > 0).cpu().numpy().astype(np.uint8).repeat(16, 0).repeat(16, 1); c, _ = cv2.findContours(w, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(e, c, -1, (0, 200, 60), 1); out.append(np.concatenate([a, b, e], 0))
x = np.concatenate([np.concatenate(out[:10], 1)]); cv2.imwrite(sys.argv[3], cv2.cvtColor(cv2.resize(x, None, fx=.38, fy=.38, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)); print('copies', int((t2.flatten(1).amax(1) > 0).sum()), 'of 10')
