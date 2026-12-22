"""The table of all cases of the third cue (appendix): per system and set, the two cues of the segmenter (Q A^g) and what LIGH, the mask decoder and untrained growth cut by Otsu's rule add as a third cue.
usage: third_tab.py combo_sum.json OUT.tex [vi]        grey: 95 % interval includes zero; bold: below zero; vi: the Vietnamese copy for the report"""
import sys, json; c = json.load(open(sys.argv[1]))['cells']; out = sys.argv[2]; VI = sys.argv[3:4] == ['vi']
M = (('sam_b', 'SAM ViT-B'), ('sam21_l', 'SAM\\,2.1 L'), ('unsamv2', 'UnSAMv2'), ('sam21_bp', 'SAM\\,2.1 B+'), ('unsamv2p', 'UnSAMv2+'))
SETS = (('spelke_all', 'SpelkeBench'), ('fbms_test', 'FBMS'), ('motion_test', 'clip chuyển động' if VI else 'held-out motion'), ('davis345', 'DAVIS-345'), ('cocopan', 'COCO'), ('grabcut', 'GrabCut'), ('berkeley', 'Berkeley'), ('sbd', 'SBD'), ('pin_val', 'PartImageNet, bộ phận' if VI else 'PartImageNet, parts'))
R = (('ours', 'L'), ('dec', 'D'), ('otsu', 'O'))
dot = (lambda s: s.replace('.', '{,}')) if VI else (lambda s: s)
def g(x):
    s = dot(f'{(x[0] if abs(x[0]) >= .05 else 0.):+.1f}').replace('-', '$-$'); return s if x[1] > 0 else (f'\\textbf{{{s}}}' if x[2] < 0 else f'\\textcolor{{gray}}{{{s}}}')
L = ['\\begin{table}[h]' if VI else '\\begin{table*}[t]', '\\centering\\scriptsize\\setlength{\\tabcolsep}{1.5pt}', '\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}l ' + ' '.join(['ccccc'] * len(M)) + '@{}}', '\\toprule',
     ' & ' + ' & '.join(f'\\multicolumn{{5}}{{c}}{{{n}}}' for _, n in M) + ' \\\\', ''.join(f'\\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}' for i in range(len(M))),
     ' & ' + ' & '.join(['$Q$ & $QA^\\gamma$ & +L & +D & +O' if VI else '$Q$ & $Q|A|^\\gamma$ & +V & +D & +O'] * len(M)) + ' \\\\', '\\midrule']
mean = {m: [[], [], [], [], []] for m, _ in M}
for st, name in SETS:
    row = [name]
    for m, _ in M:
        e = c.get(f'{m}|{st}')
        if not e: row += [''] * 5; continue
        row += [dot(f"{e['val']['own']:.1f}"), dot(f"{e['val']['cheap']:.1f}")]; mean[m][0].append(e['val']['cheap']); mean[m][4].append(e['val']['own'])
        for i, (r, _) in enumerate(R): x = e['diff'][f'{r} combined - cheap']; row.append(g(x)); mean[m][i + 1].append(x[0])
    L.append(' & '.join(row) + ' \\\\' + ('\\midrule' if st == 'cocopan' else ''))
f = lambda v: dot(f'{sum(v) / len(v):+.1f}').replace('-', '$-$')
import re; own_ = [v['diff']['ours combined - own'] for v in c.values()]; TOK = {'@POS@': str(sum(x[0] > 0 for x in own_)), '@N@': str(len(own_)), '@HARM@': str(sum(x[2] < 0 for x in own_))}   # against the confidence alone, for the caption
CAP_EN = ('\\caption{\\textbf{All cases of the third cue.} IoU (\\%; SpelkeBench: official mIoU) of the mask chosen by the confidence $Q$ of the segmenter and the area $|A|$ of its masks, and what a third cue adds to it, all exponents set on the development sets; $Q$, the confidence alone. V, the expected IoU under the belief of \\ours{} (\\cref{eq:third}); D, the overlap with the one answer of the mask decoder trained on the same videos; O, the same for untrained growth cut by Otsu\'s rule. The two systems on the right took over the exponents of their relatives, and the four sets below the line were scored with these rules only after all exponents had been frozen ($Q$ and \\cref{eq:judge} had been scored on them). Against $Q$ alone \\cref{eq:third} is ahead in @POS@ of @N@ cases, clearly behind in @HARM@ (COCO, parts); on held-out motion and parts \\cref{eq:judge} alone is better than \\cref{eq:third} for every system. Grey: the 95\\,\\% interval over images (clips) includes zero; bold: it lies below zero.}', '\\label{tab:third}')
CAP_VI = ('\\caption{Mọi trường hợp của tín hiệu thứ ba. IoU (\\%; SpelkeBench: mIoU chính thức) của mặt nạ chọn bằng độ tự tin $Q$ của hệ và diện tích $A$ của mặt nạ, và phần một tín hiệu thứ ba thêm vào; mọi số mũ chọn trên bộ phát triển; $Q$: chỉ độ tự tin. L: IoU kỳ vọng $V$ theo niềm tin của LIGH; D: độ trùng với đáp án duy nhất của bộ giải mã mặt nạ học từ cùng video; O: cũng vậy, cho lan không học cắt theo quy tắc Otsu. Hai hệ bên phải dùng lại số mũ của hệ cùng họ; bốn bộ dưới vạch chỉ được chấm bằng các luật này sau khi mọi số mũ đã khoá ($Q$ và điểm dừng của LIGH một mình đã được chấm trên chúng). So với chỉ $Q$, cách ghép ba tín hiệu hơn ở @POS@ trong @N@ trường hợp, kém rõ ở @HARM@ (COCO, bộ phận); trên clip chuyển động và bộ phận, điểm dừng của LIGH một mình tốt hơn cách ghép ở mọi hệ. Chữ xám: khoảng tin cậy 95\\,\\% theo ảnh (clip) chứa 0; chữ đậm: nằm dưới 0.}', '\\label{tab:bathu}')
L += ['\\midrule', ('trung bình' if VI else 'mean') + ' & ' + ' & '.join(dot(f"{sum(mean[m][4]) / len(mean[m][4]):.1f}") + ' & ' + dot(f"{sum(mean[m][0]) / len(mean[m][0]):.1f}") + ' & ' + ' & '.join(f(mean[m][i]) for i in (1, 2, 3)) for m, _ in M) + ' \\\\', '\\bottomrule', '\\end{tabular}}',
      *(CAP_VI if VI else CAP_EN), '\\end{table}' if VI else '\\end{table*}']
open(out, 'w').write(re.sub('@(POS|N|HARM)@', lambda q: TOK[q.group(0)], '\n'.join(L) + '\n')); print('\n'.join(L[8:20]))
