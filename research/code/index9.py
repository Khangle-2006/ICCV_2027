"""Index tables that trace the per-object results back to the data: the clip of every DAVIS-345 frame, the Kinetics-400 clips of each part, the COCO images used for development.
davis345_clips.csv: object (row of the davis345 tables), clip, frame, developed on (1: the clip belongs to the DAVIS train split, which the development set davis_train uses; 0: one of the 137 frames
  from clips that no development set uses). Intervals on DAVIS-345 resample these 50 clips.
k400_parts.csv: part, clip, file, anchors with flow (of two), use. k400_motion.py makes one part from one folder of 1,000 clips; p0-p5 train (training keeps only the anchors
  with enough motion, see aug9.py), p6-p7 are the held-out motion test.
  The group of a motion test object is 100000 * part + clip.
coco_dev_images.csv: the 800 COCO val2017 images the development set coco_dev uses; the sealed COCO panoptic draw leaves them out.
usage: index9.py S OUTDIR"""
import sys, csv, numpy as np
S, OUT = sys.argv[1:3]
z = np.load(S + '/r5/rev/evalcode/davis345_match.npz'); assert len(z['clip']) == 345 and (~z['train']).sum() == 137 and len(set(z['clip'].tolist())) == 50
with open(f'{OUT}/davis345_clips.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['object', 'clip', 'frame', 'developed on'])
    for i, (c, fr, t) in enumerate(zip(z['clip'], z['frame'], z['train'])): w.writerow([i, c, fr, int(t)])
n = {}
with open(f'{OUT}/k400_parts.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['part', 'clip', 'file', 'anchors with flow', 'use'])
    for p in range(8):
        m = np.load(f'{S}/r4/k400/p{p}_meta.npz'); assert len(m['files']) == 1000 and len(m['clip']) == len(m['ok']); ok = np.bincount(m['clip'][m['ok']], minlength=1000)
        for i, fn in enumerate(m['files']): w.writerow([f'p{p}', i, fn, int(ok[i]), 'training' if p < 6 else 'held-out motion test'])
        n[f'p{p}'] = (int(ok.sum()), int((ok > 0).sum()))
c = np.load(S + '/r4/out/cocodev_raw.npz')['names']; assert len(set(c.tolist())) == len(c) == 800
with open(f'{OUT}/coco_dev_images.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['image']); [w.writerow([x]) for x in c]
tr = [n[f'p{p}'] for p in range(6)]
print('davis345: 345 frames, 50 clips, 137 not developed on | kinetics anchors with flow / clips with one, training parts:', sum(a for a, _ in tr), sum(b for _, b in tr), '| test parts:', n['p6'], n['p7'], '| coco dev images: 800')
