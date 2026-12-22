"""Clips of any length -> anchors for self-supervised training (same measurements as k400_motion.py; several anchor times per clip).
No label of any kind is read.   usage: motion9.py SCRATCH CLIPDIR OUTPREFIX FIRST LAST "3,9,15,21" [workers]"""
import sys, os, glob, subprocess, time
S, CD, OUT, A0, A1 = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); T0 = tuple(float(v) for v in sys.argv[6].split(',')); NW = int(sys.argv[7]) if len(sys.argv) > 7 else 12
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
torch.set_num_threads(2); FPS, HOR, PRE = 12, (-8, -4, 4, 8), 8; NF = 17


class Clips(Dataset):
    def __init__(s, files): s.f = files
    def __len__(s): return len(s.f) * len(T0)
    def __getitem__(s, i):
        f = s.f[i // len(T0)]; t = T0[i % len(T0)]; vf = f"fps={FPS},scale='if(gt(iw,ih),-2,256)':'if(gt(iw,ih),256,-2)':flags=area,crop=256:256"
        try: o = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(t), '-i', f, '-t', '1.8', '-vf', vf, '-frames:v', str(NF), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout
        except Exception: o = b''
        if len(o) // (256 * 256 * 3) < NF: return i, torch.zeros(1 + len(HOR), 3, 256, 256, dtype=torch.uint8), False
        x = torch.frombuffer(bytearray(o[:NF * 256 * 256 * 3]), dtype=torch.uint8).reshape(NF, 256, 256, 3)[[PRE] + [PRE + h for h in HOR]]; return i, x.permute(0, 3, 1, 2).contiguous(), True


def main():
    from torchvision.models.optical_flow import raft_small
    d = 'cuda'; torch.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC', '.3'))); files = sorted(glob.glob(CD + '/*.mp4'))[A0:A1]; ds = Clips(files); n = len(ds); H = len(HOR); print('clips', len(files), 'anchors', n, flush=True)
    net = raft_small(weights=None); net.load_state_dict(torch.load(S + '/torch_home/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth', map_location='cpu')); net = net.to(d).eval(); mm = lambda nme, shp, dt: np.lib.format.open_memmap(f'{OUT}_{nme}.npy', mode='w+', dtype=dt, shape=shp)
    I = mm('img', (n, 256, 256, 3), np.uint8); FL = mm('flow', (n, H, 64, 64, 4), np.float16); ok = np.zeros(n, bool); clip = np.repeat(np.arange(len(files)), len(T0)); yy, xx = torch.meshgrid(torch.arange(448., device=d), torch.arange(448., device=d), indexing='ij')
    def warp(f, g): return F.grid_sample(f, torch.stack([(xx + g[:, 0]) / 447 * 2 - 1, (yy + g[:, 1]) / 447 * 2 - 1], -1), align_corners=True, padding_mode='border')
    t0 = time.time(); k = 0
    for ids, x, good in DataLoader(ds, batch_size=8, num_workers=NW, prefetch_factor=3, shuffle=False):
        ids = ids[good]; x = x[good]
        if len(ids):
            x = x.to(d, non_blocking=True).float() / 255; b = len(x); z = F.interpolate(x.reshape(-1, 3, 256, 256), (448, 448), mode='bicubic', align_corners=False).clamp(0, 1).reshape(b, 1 + H, 3, 448, 448)
            with torch.no_grad():
                a = (z[:, :1].expand(b, H, 3, 448, 448).reshape(-1, 3, 448, 448) * 2 - 1); c = (z[:, 1:].reshape(-1, 3, 448, 448) * 2 - 1); fw, bw = [], []
                for q in range(0, len(a), 16): fw.append(net(a[q:q + 16], c[q:q + 16], num_flow_updates=12)[-1]); bw.append(net(c[q:q + 16], a[q:q + 16], num_flow_updates=12)[-1])
                fw, bw = torch.cat(fw), torch.cat(bw); bb = warp(bw, fw); tx, ty = xx + fw[:, 0], yy + fw[:, 1]; con = ((fw + bb).pow(2).sum(1) < 0.01 * (fw.pow(2).sum(1) + bb.pow(2).sum(1)) + 1.0) & (tx >= 0) & (tx <= 447) & (ty >= 0) & (ty <= 447)
                f14 = fw / 14; m = F.avg_pool2d(f14, 7); v = (F.avg_pool2d(f14 ** 2, 7) - m ** 2).clamp_min(0).mean(1, keepdim=True); o = F.avg_pool2d(con.float()[:, None], 7); fl = torch.cat([m, v, o], 1).permute(0, 2, 3, 1).reshape(b, H, 64, 64, 4)
            j = ids.numpy(); I[j] = (x[:, 0] * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy(); FL[j] = fl.clamp(-60, 60).half().cpu().numpy(); ok[j] = True
        k += 1
        if k % 50 == 0: print(k * 8, 'of', n, round(time.time() - t0), 's', flush=True)
    for a in (I, FL): a.flush()
    np.savez(f'{OUT}_meta.npz', ok=ok, clip=clip, files=np.array([os.path.basename(f) for f in files]), hor=np.array(HOR) / FPS); print('done', int(ok.sum()), 'anchors in', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__': main()
