# Mã thử nghiệm trong lúc phát triển

Các script ở đây không cần để dựng lại các con số của bài; mã ấy nằm ở `../code`. Chúng được đưa lên cho đủ: phiên bản cũ, ý đã thử rồi bỏ, phép đối chiếu bản phát hành với mã nghiên cứu (`agree*.py`), kiểm chứng các mệnh đề bằng cách liệt kê (`prop*.py`), đo thời gian, và các lệnh shell đã thật sự chạy. Chưa dọn: đường dẫn đã được thay bằng tên chung (`<WORK>`, `<LIGH_BIG>`, …; xem README ở thư mục gốc), nên phần lớn phải sửa đường dẫn mới chạy được. Vài script cần mô-đun không có ở đây: `common.py` (cho `agree.py`, `agree_ask.py`; chưa phát hành) và `ev.py` của vòng 3 (cho `split.py`, `teacher9.py`; nay có ở `../code`).

| Thư mục | Nội dung |
|---|---|
| `code/` | Các script nghiên cứu khác, phần lớn là bản trước của mã trong `../code` |
| `exp/` | Phép thử và kiểm tra trên bộ phát triển, đối chiếu bản phát hành, kiểm chứng mệnh đề |
| `run/` | Lệnh shell đã chạy: huấn luyện, chấm, chọn mặt nạ |
