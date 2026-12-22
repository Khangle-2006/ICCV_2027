"""Chạy thử LIGH trên một ảnh.

    python thu.py TRONG_SO.pt ANH.jpg X Y KET_QUA.png [BACKBONE.safetensors]

X, Y: điểm chọc, tính theo phần của chiều rộng và chiều cao ảnh (0 đến 1).
Ảnh kết quả gồm bốn ô: đáp án đầu tiên, hai đáp án khác, và đáp án nếu câu hỏi của mô hình được trả lời "có" hoặc "không"."""
import sys

import cv2
import numpy as np

from ligh import LIGH

BLUE, ORANGE, GREEN = (37, 125, 224), (244, 114, 48), (0, 184, 148)


def paint(image, mask, colour):
    """vùng tô màu nhẹ, phần còn lại xám đi"""
    grey = image.mean(-1, keepdims=True) * .45 + 130
    out = np.where(mask[..., None], .65 * image + .35 * np.array(colour), grey).astype(np.uint8)
    lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(out.copy(), lines, -1, colour, max(1, round(max(mask.shape) / 320)))


def dot(image, xy, colour, text=''):
    h, w = image.shape[:2]
    c, r = (int(xy[0] * w), int(xy[1] * h)), max(4, round(max(h, w) / 90))
    cv2.circle(image, c, r + 2, (255, 255, 255), -1)
    cv2.circle(image, c, r, colour, -1)
    if text:
        cv2.putText(image, text, (c[0] + r + 4, c[1] + r), cv2.FONT_HERSHEY_SIMPLEX, r / 9, (25, 25, 25), max(1, r // 4), cv2.LINE_AA)
    return image


def main():
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    weights, file, x, y, out = sys.argv[1:6]
    poke = (float(x), float(y))
    image = cv2.imread(file)
    if image is None:
        sys.exit(f'không đọc được ảnh {file}')
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    net = LIGH.load(weights, sys.argv[6] if len(sys.argv) > 6 else None)

    scene = net.look(image, poke)
    first, *others = scene.alternatives(3)
    print(f'đáp án đầu: kỳ vọng IoU {first.value:.2f}, chiếm {100 * first.mask.mean():.1f} % ảnh')
    cells = [dot(paint(image, first.mask, BLUE), poke, BLUE)]
    other = image.copy()
    for i, (a, colour) in enumerate(zip(others, (ORANGE, GREEN))):
        print(f'đáp án {i + 2}: kỳ vọng IoU {a.value:.2f}, chiếm {100 * a.mask.mean():.1f} % ảnh')
        lines, _ = cv2.findContours(a.mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(other, lines, -1, colour, max(2, round(max(image.shape) / 250)))
    cells.append(dot(other, poke, BLUE))

    question = scene.ask()
    if question is None:
        print('mô hình không có gì để hỏi')
    else:
        print(f'câu hỏi: điểm ({question.xy[0]:.3f}, {question.xy[1]:.3f}) có thuộc vật không? '
              f'mô hình đoán "có" với xác suất {question.yes:.2f}; biết câu trả lời thì IoU kỳ vọng tăng thêm {question.gain:.2f}')
        for yes, colour in ((True, GREEN), (False, ORANGE)):
            s = net.look(image, poke).reply(question, yes)
            cells.append(dot(dot(paint(image, s.answer().mask, BLUE), poke, BLUE), question.xy, colour, 'co' if yes else 'khong'))
    cv2.imwrite(out, cv2.cvtColor(np.concatenate(cells, 1), cv2.COLOR_RGB2BGR))
    print('đã ghi', out)


if __name__ == '__main__':
    main()
