"""Table of "the mask decoder draws, our stop chooses" (appendix): the ways of choosing among the decoder's twelve masks on four test sets.
usage: decstop_tab.py OUTDIR OUT.tex [vi]      reads OUTDIR/decpick.json (decpick_rule.py: per-poke IoU) and OUTDIR/decpick_off.json (decpick_off.py: SpelkeBench, official AR and mIoU); a missing set shows a dash"""
import sys, os, json; d, out = sys.argv[1:3]; VI = sys.argv[3:4] == ['vi']
dot = (lambda s: s.replace('.', '{,}').replace('-', '$-$')) if VI else (lambda s: s.replace('-', '$-$'))   # decimal comma in Vietnamese; a minus sign, not a hyphen
P = json.load(open(f'{d}/decpick.json')) if os.path.exists(f'{d}/decpick.json') else {}; O = json.load(open(f'{d}/decpick_off.json')) if os.path.exists(f'{d}/decpick_off.json') else None
COLS = [('off', 0), ('off', 1), ('fbms_test', None), ('motion_test', None), ('davis345', None)]
HEAD = ('SpelkeBench AR', 'mIoU', 'FBMS', 'chuyển động giữ kín' if VI else 'held-out motion', 'DAVIS-345')
ROWS = (('own', 'bộ giải mã tự chọn ($Q$)' if VI else 'the decoder\'s own choice ($Q$)'), ('V', '$V$, công thức (7)' if VI else '$V$, \\cref{eq:judge}'), ('VQ', '$V\\,Q$'),
        ('near', 'gần đáp án của LIGH nhất' if VI else 'the mask nearest our answer'), ('ours', 'đáp án của chính LIGH' if VI else 'our own answer'), ('best', 'tốt nhất trong 12' if VI else 'best of the twelve'))
DIFFS = (('V-own', '$V$ trừ bộ giải mã tự chọn' if VI else '$V$ minus the decoder\'s choice'), ('V-ours', '$V$ trừ đáp án của LIGH' if VI else '$V$ minus our answer'))
def val(c, a):
    st, i = c
    if st == 'off': return O and O['mean'][a][i]
    return P.get(st, {}).get('mean', {}).get(a)
def dif(c, k):
    st, i = c
    if st == 'off': return O and O['diff'][k][i]
    return P.get(st, {}).get('diff', {}).get(k)
f1 = lambda x: '--' if x is None else dot(f'{x:.1f}')
L = ['\\begin{table}[h]' if VI else '\\begin{table}[t]', '\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\\resizebox{\\linewidth}{!}{%', '\\begin{tabular}{@{}lccccc@{}}', '\\toprule', ' & ' + ' & '.join(HEAD) + ' \\\\', '\\midrule']
for a, name in ROWS:
    v = [val(c, a) for c in COLS]; best = [max((val(c, r) for r, _ in ROWS if r != 'best' and val(c, r) is not None), default=None) for c in COLS]
    L.append(name + ' & ' + ' & '.join((f'\\textbf{{{f1(x)}}}' if x is not None and a != 'best' and abs(x - b) < 1e-9 else f1(x)) for x, b in zip(v, best)) + ' \\\\')
L.append('\\midrule')
for k, name in DIFFS:
    v = [dif(c, k) for c in COLS]
    L.append(name + ' & ' + ' & '.join('--' if x is None else dot(f'{x[0]:+.1f}') + '\\,{\\tiny[' + dot(f'{x[1]:+.1f}') + (';\\,' if VI else ',\\,') + dot(f'{x[2]:+.1f}') + ']}' for x in v) + ' \\\\')
L += ['\\bottomrule', '\\end{tabular}}']
if VI: L += ['\\caption{\\textbf{Bộ giải mã vẽ, LIGH chọn.} Bộ giải mã mặt nạ học trên cùng các video trả 12 mặt nạ cho mỗi cú chọc; chọn bằng IoU nó tự đoán ($Q$), bằng $V$ của LIGH (công thức (7)), bằng $V\\,Q$, hoặc lấy mặt nạ gần đáp án của LIGH nhất. Bộ kiểm tra, trung bình ba hạt giống; SpelkeBench: AR và mIoU chính thức, các bộ khác IoU trung bình (FBMS và clip giữ kín: mỗi clip một phiếu). Đáp án của LIGH tính từ các chuỗi đã lưu, có thể lệch bảng chính ở chữ số cuối. Hai dòng dưới: hiệu số với khoảng tin cậy 95\\,\\% (theo ảnh; theo clip ở FBMS, clip giữ kín và DAVIS). In đậm: cao nhất trong cột, không kể dòng ``tốt nhất\'\'.}', '\\label{tab:decstop}', '\\end{table}']
else: L += ['\\caption{\\textbf{The mask decoder draws, our stop chooses.} The decoder trained on the same videos returns twelve masks for a poke; we choose among them by the IoU it predicts ($Q$), by our value $V$ (\\cref{eq:judge}), by $V\\,Q$, or take the mask nearest our own answer. Test sets, mean of three seeds; SpelkeBench: official AR and mIoU, the others mean IoU (FBMS and held-out motion: clips weighted equally). Our answer is scored from the stored chains and can differ from \\cref{tab:spelke} in the last digit. Below: differences with 95\\,\\% intervals (images; clips for FBMS, held-out motion and DAVIS). Bold: best in the column, the last row aside.}', '\\label{tab:decstop}', '\\end{table}']
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[4:15]))
