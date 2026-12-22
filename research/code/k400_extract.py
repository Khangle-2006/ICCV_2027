"""Kinetics-400 clips -> anchors for self-supervised training.
For each clip two anchor frames (256x256 centre crop, the same source resolution as SpelkeBench); for each anchor
  * frozen DINOv2 ViT-S/14-reg4 tokens of the anchor at 448x448 (32x32x384, float16)
  * RAFT-small flow (synthetic-only weights) to the frames 0.33 s and 0.67 s before and after, checked forward-backward,
    pooled to 64x64 cells: mean displacement (token units), within-cell variance, fraction of consistent pixels.
No label of any kind is read. usage: k400_extract.py SCRATCH CLIPDIR OUTPREFIX [max_clips] [workers]"""
import sys, os, glob, subprocess, time
S, CD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; MAXC = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9; NW = int(sys.argv[5]) if len(sys.argv) > 5 else 16
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
torch.set_num_threads(2); FPS, HOR, PRE = 12, (-8, -4, 4, 8), 8; T0 = (1.0, 5.5); NF = 17


class Clips(Dataset):
    def __init__(s, files): s.f = files
    def __len__(s): return len(s.f) * len(T0)
    def __getitem__(s, i):
        f = s.f[i // len(T0)]; t = T0[i % len(T0)]
        vf = f"fps={FPS},scale='if(gt(iw,ih),-2,256)':'if(gt(iw,ih),256,-2)':flags=area,crop=256:256"
        try:
            o = subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-ss', str(t), '-i', f, '-t', '1.8', '-vf', vf, '-frames:v', str(NF), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60).stdout
        except Exception: o = b''
        n = len(o) // (256 * 256 * 3)
        if n < NF: return i, torch.zeros(1 + len(HOR), 3, 256, 256, dtype=torch.uint8), False
        x = torch.frombuffer(bytearray(o[:NF * 256 * 256 * 3]), dtype=torch.uint8).reshape(NF, 256, 256, 3)[[PRE] + [PRE + h for h in HOR]]
        return i, x.permute(0, 3, 1, 2).contiguous(), True


def main():
    import timm, safetensors.torch as st
    from torchvision.models.optical_flow import raft_small
    d = 'cuda'; torch.cuda.set_per_process_memory_fraction(0.4)
    files = sorted(glob.glob(CD + '/**/*.mp4', recursive=True))[:MAXC]; ds = Clips(files); n = len(ds); H = len(HOR); print('clips', len(files), 'anchors', n, flush=True)
    net = raft_small(weights=None); net.load_state_dict(torch.load(S + '/torch_home/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth', map_location='cpu')); net = net.to(d).eval()
    vit = timm.create_model('vit_small_patch14_reg4_dinov2.lvd142m', pretrained=False, dynamic_img_size=True, num_classes=0)
    vit.load_state_dict(st.load_file(S + '/data/dinov2_vits14_reg4.safetensors')); vit = vit.to(d).eval(); npre = vit.num_prefix_tokens
    mean = torch.tensor([.485, .456, .406], device=d)[None, :, None, None]; std = torch.tensor([.229, .224, .225], device=d)[None, :, None, None]
    mm = lambda nme, shp, dt: np.lib.format.open_memmap(f'{OUT}_{nme}.npy', mode='w+', dtype=dt, shape=shp)
    I = mm('img', (n, 256, 256, 3), np.uint8); FE = mm('feat', (n, 32, 32, 384), np.float16); F2 = mm('feat2', (n, 32, 32, 384), np.float16); FL = mm('flow', (n, H, 64, 64, 4), np.float16); ok = np.zeros(n, bool); clip = np.repeat(np.arange(len(files)), len(T0))
    yy, xx = torch.meshgrid(torch.arange(448., device=d), torch.arange(448., device=d), indexing='ij')
    def warp(f, g): return F.grid_sample(f, torch.stack([(xx + g[:, 0]) / 447 * 2 - 1, (yy + g[:, 1]) / 447 * 2 - 1], -1), align_corners=True, padding_mode='border')
    t0 = time.time(); k = 0
    for ids, x, good in DataLoader(ds, batch_size=8, num_workers=NW, prefetch_factor=3, shuffle=False):
        ids = ids[good]; x = x[good]
        if len(ids):
            x = x.to(d, non_blocking=True).float() / 255; b = len(x); z = F.interpolate(x.reshape(-1, 3, 256, 256), (448, 448), mode='bicubic', align_corners=False).clamp(0, 1).reshape(b, 1 + H, 3, 448, 448)
            with torch.no_grad():
                t = vit.forward_features((z[:, 0] - mean) / std)[:, npre:].reshape(b, 32, 32, 384); t2 = vit.forward_features((z[:, H] - mean) / std)[:, npre:].reshape(b, 32, 32, 384)   # t2: last horizon (+0.67 s)
                a = (z[:, :1].expand(b, H, 3, 448, 448).reshape(-1, 3, 448, 448) * 2 - 1); c = (z[:, 1:].reshape(-1, 3, 448, 448) * 2 - 1); fw, bw = [], []
                for q in range(0, len(a), 16): fw.append(net(a[q:q + 16], c[q:q + 16], num_flow_updates=12)[-1]); bw.append(net(c[q:q + 16], a[q:q + 16], num_flow_updates=12)[-1])
                fw, bw = torch.cat(fw), torch.cat(bw); bb = warp(bw, fw); tx, ty = xx + fw[:, 0], yy + fw[:, 1]
                con = ((fw + bb).pow(2).sum(1) < 0.01 * (fw.pow(2).sum(1) + bb.pow(2).sum(1)) + 1.0) & (tx >= 0) & (tx <= 447) & (ty >= 0) & (ty <= 447)
                f14 = fw / 14; m = F.avg_pool2d(f14, 7); v = (F.avg_pool2d(f14 ** 2, 7) - m ** 2).clamp_min(0).mean(1, keepdim=True); o = F.avg_pool2d(con.float()[:, None], 7)
                fl = torch.cat([m, v, o], 1).permute(0, 2, 3, 1).reshape(b, H, 64, 64, 4)
            j = ids.numpy(); I[j] = (x[:, 0] * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy(); FE[j] = t.half().cpu().numpy(); F2[j] = t2.half().cpu().numpy(); FL[j] = fl.clamp(-60, 60).half().cpu().numpy(); ok[j] = True
        k += 1
        if k % 50 == 0: print(k * 8, 'of', n, round(time.time() - t0), 's', flush=True)
    for a in (I, FE, F2, FL): a.flush()
    np.savez(f'{OUT}_meta.npz', ok=ok, clip=clip, files=np.array([os.path.basename(f) for f in files]), hor=np.array(HOR) / FPS); print('done', int(ok.sum()), 'anchors in', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__': main()
