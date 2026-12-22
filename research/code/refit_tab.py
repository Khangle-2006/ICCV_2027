"""Table of the re-fitted score head (appendix): per system, the rules of refit_combo.py on the nine test sets and their mean.
usage: refit_tab.py OUTDIR OUT.tex [vi]       reads OUTDIR/refitcombo_{sam_b,sam21_l}.json (a system without a file is left out)"""
import sys, os, re, json, numpy as np; d, out = sys.argv[1:3]; VI = sys.argv[3:4] == ['vi']
AREA = (lambda t: t) if VI else (lambda t: re.sub(r'(?<![|\\])A\^', '|A|^', t).replace('$A$: area', '$|A|$: area'))   # English: the area of a mask is |A|
SETS = ('spelke_all', 'fbms_test', 'motion_test', 'davis345', 'cocopan', 'grabcut', 'berkeley', 'sbd', 'pin_val')
HEAD = ('Spelke', 'FBMS', 'chuyển động' if VI else 'motion', 'DAVIS', 'COCO', 'GrabCut', 'Berkeley', 'SBD', 'bộ phận' if VI else 'parts', 'trung bình' if VI else 'mean')
RULES = (('own', 'độ tự tin $Q$' if VI else 'own confidence $Q$'), ('cheap', '$Q\\,A^{\\gamma}$'), ('refit', 'đầu học lại $Q\'$' if VI else 're-fitted head $Q\'$'), ('refitcues', '$Q\'\\,A^{\\gamma}$'),
         ('ours alone', '$V$, công thức (7)' if VI else '$V$, \\cref{eq:judge}'), ('ours', '$V\\,Q^a A^{\\gamma}$, công thức (8)' if VI else '$V\\,Q^a A^{\\gamma}$, \\cref{eq:third}'), ('oursrefit', '$V\\,Q\'^a A^{\\gamma}$'), ('best', 'tốt nhất có thể' if VI else 'best possible'))
NAME = dict(sam_b='SAM ViT-B', sam21_l='SAM\\,2.1 Hiera-L'); dot = (lambda s: s.replace('.', '{,}')) if VI else (lambda s: s)
L = ['\\begin{table}[h]' if VI else '\\begin{table*}[t]', '\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}', '\\begin{tabular}{@{}l' + 'c' * len(SETS) + '|c@{}}', '\\toprule', ' & ' + ' & '.join(HEAD) + ' \\\\']
for m in ('sam_b', 'sam21_l'):
    f = f'{d}/refitcombo_{m}.json'
    if not os.path.exists(f): continue
    e = json.load(open(f)); T = e['test']
    if any(st not in T for st in SETS): continue
    val = {st: {k: (v['official'][1] if 'official' in v else v['mean']) for k, v in T[st].items() if isinstance(v, dict) and 'mean' in v} for st in SETS}
    L += ['\\midrule', f'\\multicolumn{{{len(SETS) + 2}}}{{@{{}}l}}{{\\emph{{{NAME[m]}}}' + (f', đầu học lại kiểu ``{e["kind"]}\'\'' if VI else f', re-fitted head of kind ``{e["kind"]}\'\'') + '} \\\\']
    for k, name in RULES:
        row = [val[st][k] for st in SETS]; best = {st: max(val[st][r] for r, _ in RULES if r != 'best') for st in SETS}
        cell = lambda st, x: (f'\\textbf{{{dot(f"{x:.1f}")}}}' if k != 'best' and abs(x - best[st]) < 1e-9 else dot(f'{x:.1f}'))
        L.append(name + ' & ' + ' & '.join(cell(st, x) for st, x in zip(SETS, row)) + ' & ' + dot(f'{np.mean(row):.1f}') + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}']
if VI: L += ['\\caption{Đầu chấm điểm của SAM học lại bằng nhãn chuyển động của LIGH, trên chín bộ kiểm tra (IoU, \\%; SpelkeBench: mIoU chính thức; PartImageNet: bộ phận). $Q$: độ tự tin của chính hệ; $A$: diện tích mặt nạ; $V$: IoU kỳ vọng theo niềm tin của LIGH. Kiểu đầu học lại và mọi số mũ chọn trên bộ phát triển; ba hạt giống cho cả hai bên. In đậm: cao nhất trên mỗi bộ, không kể dòng cuối.}', '\\label{tab:hoclai}', '\\end{table}']
else: L += ['\\caption{\\textbf{The score head of the segmenter, fitted again to our labels of motion}, test sets (IoU, \\%; SpelkeBench: official mIoU; PartImageNet: parts). $Q$: the confidence of the system, $Q\'$: the re-fitted head, $A$: area of the mask, $V$: expected IoU under our belief. The kind of head and all exponents were chosen on the development sets; three seeds on both sides. Bold: best on each set, the last row aside.}', '\\label{tab:refit}', '\\end{table*}']
open(out, 'w').write(AREA('\n'.join(L) + '\n')); print('\n'.join(L[5:16]))
