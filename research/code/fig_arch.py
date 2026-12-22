"""Puts the pieces of the overview figure into the folder of the paper.   usage: fig_arch.py PARTS FIGDIR"""
import sys, cv2, shutil; P, F = sys.argv[1:3]
for n in 'look grow a1 a2 q1 c2 s_img s_flow0 s_flow1 s_flow2 s_flow3 s_evid'.split():
    a = cv2.imread(f'{P}/{n}.png'); w = 560 if n in ('look', 'grow', 'a1', 'a2', 'q1', 'c2') else 300; h = round(a.shape[0] * w / a.shape[1]); cv2.imwrite(f'{F}/arch_{n}.jpg', cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
shutil.copy(f'{P}/curves.pdf', f'{F}/arch_curves.pdf')
