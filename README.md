# LIGH, vòng 5: một niềm tin về chỗ dừng

Cho một ảnh và một điểm chọc, LIGH trả về vùng sẽ chuyển động cùng điểm đó. Nó học từ video, không dùng mặt nạ do người vẽ.

Kho này chứa mã, trọng số đã học và kết quả thí nghiệm của vòng 5: mã chạy suy luận; mã huấn luyện và chấm điểm đã dùng cho mọi con số; kết quả từng vật trên các bộ giữ kín; các số tổng hợp; nhật ký chạy.

## Có gì trong kho

| Đường dẫn | Nội dung |
|---|---|
| `code/ligh.py` | Toàn bộ kiến trúc trong một tệp, chỉ để chạy suy luận |
| `code/thu.py` | Chạy thử trên một ảnh: đáp án đầu, đáp án khác, câu hỏi, và ảnh kết quả |
| `code/decisions.py` | Riêng phần quyết định, dùng được cho mọi mô hình trả về các mặt nạ lồng nhau kèm IoU dự đoán |
| `weights/ligh_s0.pt`, `_s1`, `_s2` | Trọng số của ba lần huấn luyện độc lập, đúng cấu hình đã khoá |
| `requirements.txt` | Thư viện cần để chạy `code/` |
| `research/code/` | Mã huấn luyện, chấm điểm, kiểm chứng minh và vẽ hình đã dùng cho mọi con số; cách chạy ở `research/code/README.md` |
| `research/dev/` | Mã thử nghiệm trong lúc phát triển, không cần để dựng lại các con số (`research/dev/README.md`) |
| `research/download/` | Lệnh tải backbone (bản sao của `timm` trên Hugging Face) và vài bộ dữ liệu (trang chính thức, hoặc bản sao công khai trên Google Drive và Hugging Face), rồi giải nén |
| `results/` | Kết quả từng vật trên các bộ giữ kín (CSV): một cú chọc (`oneclick_*`), nhiều cú (`clicks_*`), câu hỏi (`questions_*`), ai chọn mặt nạ (`stop_*`), bộ giải mã vẽ / LIGH chọn (`decoder_masks_*`), SpelkeBench (`spelkebench_*`); ba bảng chỉ mục: clip của từng khung DAVIS-345 (`davis345_clips.csv`; khoảng tin cậy trên DAVIS-345 lấy mẫu lại theo 50 clip này), clip Kinetics-400 của từng phần (`k400_parts.csv`), ảnh COCO của bộ phát triển (`coco_dev_images.csv`) |
| `results/summary/` | Số tổng hợp (JSON) mà các bảng và hình được tính từ đó, do các script trong `research/code` ghi ra; `so_lieu9.py` và các script vẽ bảng đọc chúng ở `$LIGH_BIG/out` |
| `results/dev/` | Kết quả trên bộ phát triển lúc chọn cấu hình, và vài lượt chạy thử (JSON) |
| `logs/` | Nhật ký chạy: huấn luyện (`R_full_s*`, `A_s*`), chấm và chọn mặt nạ trên các bộ giữ kín (`sealpick_*`, `askmask_*`, `known_test_*`, `two_*`, …); `logs/dev/`: các lượt trên bộ phát triển |

## Đường dẫn trong các tệp

Đường dẫn của máy chạy thí nghiệm đã được thay bằng tên chung: `<WORK>` là thư mục làm việc (tham số đầu tiên của các script), `<LIGH_BIG>` là thư mục trên ổ lớn (biến môi trường `LIGH_BIG`, xem `research/code/paths.py`), `<ROOT>` là thư mục gốc của kho, `<ROUND4>` là mã của vòng 4, `<VENV>` là môi trường Python (venv) chứa `torch`; `<HOME>`, `<DISK>`, `<TMP>`, `<HOST>`, `<USER>` là thư mục nhà, ổ đĩa, thư mục tạm, tên máy và tên người dùng. Mã trong `research/code` là đúng bản đã chạy: ngoài `LIGH_BIG` nó còn cần vài tệp trong `WORK` từ vòng 3 và 4 chưa phát hành (danh sách và cách dựng lại ở `research/code/README.md`). Mã trong `research/dev` thì phải sửa đường dẫn trước.

## Không có trong kho

- Bản thảo bài báo (chưa công bố), báo cáo, tệp ghi trước cấu hình và thước đo, nhật ký và tệp tiến độ. "Công thức (8)", "mục 4.3" và "phụ lục" bên dưới là của bản thảo ấy.
- Mã, trọng số và dữ liệu của bên thứ ba: SAM, SAM 2.1, UnSAM, UnSAMv2; backbone DINOv3 (tải qua `timm`, theo DINOv3 License) và các backbone chỉ dùng lúc sàng lọc: DINOv2, PE-Spatial-S16, TIPSv2-B/14 (Apache-2.0 theo nhãn của `timm`); RAFT-small của `torchvision` với trọng số C_T_V2 (BSD-3-Clause) để tính nhãn chuyển động; các bộ dữ liệu (Kinetics-400, SpelkeBench, COCO panoptic, PartImageNet, FBMS-59, DAVIS, GrabCut, Berkeley, SBD; Charades, SegTrackv2 và MVP chỉ dùng lúc phát triển hoặc chỉ được tải về). Cách mô phỏng cú chọc của RITM/SimpleClick (`research/code/sets5.py`) và thước đo của SpelkeBench (`research/code/official.py`) được viết lại, không chép mã. Hãy tải từ trang chính thức của từng nơi.
- Nhãn chuyển động, token đã tính sẵn và các tệp kết quả gốc của từng cú chọc (`.npz`, 744 MB); các bảng CSV trong `results/` chứa các con số của chúng.

## Giấy phép

Kho chưa có tệp giấy phép cho mã, trọng số và kết quả. Các đầu nhỏ trong `weights/` không chứa tham số nào của DINOv3 nhưng chỉ chạy được cùng backbone DINOv3 ViT-S+/16 của Meta. Backbone ấy theo DINOv3 License (https://ai.meta.com/resources/models-and-libraries/dinov3-license/), nên ai chạy `code/` cũng phải theo giấy phép đó.

## Chạy thử

Cần `torch`, `timm` từ bản 1.0.20 (bản có DINOv3), `opencv-python`, `numpy` (`pip install -r requirements.txt`; đã thử với torch 2.2 đến 2.16, timm 1.0.32, numpy 1.26 và 2.5, OpenCV 4.10 đến 5.1). Backbone DINOv3 ViT-S+/16 là của Meta, theo DINOv3 License (https://ai.meta.com/resources/models-and-libraries/dinov3-license/): `timm` tải trọng số ấy về ở lần chạy đầu, hoặc đưa sẵn đường dẫn tệp làm tham số thứ sáu. Chạy từ thư mục gốc:

```bash
python code/thu.py weights/ligh_s0.pt anh.jpg 0.5 0.6 ket_qua.png
python code/thu.py weights/ligh_s0.pt anh.jpg 0.5 0.6 ket_qua.png dinov3_vitsplus16.safetensors   # không cần mạng
```

Hai số sau tên ảnh là toạ độ điểm chọc, tính theo phần của chiều rộng và chiều cao ảnh. Trước khi vào mạng, ảnh được thu về cạnh dài 256 điểm ảnh như các khung lúc học và lúc chấm (`net.detail = 256`; đặt 0 thì mạng thấy cả ảnh: trên bộ phát triển, đáp án đầu tụt từ 57,8 xuống 52,0 trên các clip thuộc phần train của DAVIS, còn trên ảnh COCO luyện tập gần như không đổi, 38,7 và 39,1). Trong Python:

```python
import sys; sys.path.insert(0, 'code')     # chạy từ thư mục gốc
from ligh import LIGH
net = LIGH.load('weights/ligh_s0.pt')      # hoặc LIGH.load('weights/ligh_s0.pt', backbone_weights='dinov3_vitsplus16.safetensors')
canh = net.look(anh, (0.5, 0.6))          # anh: mảng uint8 H x W x 3, RGB

canh.answer().mask                         # đáp án tốt nhất, H x W bool
canh.answer().value                        # IoU mà mô hình kỳ vọng
canh.alternatives(3)                       # ba đáp án khác nhau, tốt nhất trước

cau = canh.ask()                           # câu hỏi có ích nhất: "điểm cau.xy có thuộc vật không?"; None nếu không còn gì đáng hỏi
if cau: canh.reply(cau, yes=True)          # trả lời; không chạy lại mạng
canh.click((0.7, 0.4), inside=False)       # hoặc tự chọc thêm: điểm này nằm ngoài vật
canh.answer()
```

## Chọn hộ mặt nạ cho hệ khác

SAM trả về ba mặt nạ cho một cú chọc, UnSAMv2 trả về một mặt nạ cho mỗi nấc của núm chỉnh. LIGH chọn hộ cái được kỳ vọng sẽ chuyển động cùng điểm chọc, không sửa mặt nạ và không học thêm:

```python
canh = net.look(anh, (0.5, 0.6))           # cùng ảnh, cùng điểm chọc đã đưa cho hệ kia
canh.judge(cac_mat_na)                     # IoU kỳ vọng V của từng mặt nạ; cac_mat_na: danh sách mảng bool H x W
cac_mat_na[canh.choose(cac_mat_na)]        # chỉ theo V
cac_mat_na[canh.choose(cac_mat_na, do_tu_tin, a=1.3, g=1.3)]   # nên dùng: V · (độ tự tin của hệ kia)^a · (diện tích)^g
```

Nên dùng dòng cuối, quy tắc ba tín hiệu (công thức (8) của bài): độ tự tin của chính hệ kia và diện tích mặt nạ (phần ảnh nó chiếm) đã là một quy tắc mạnh, niềm tin của LIGH là tín hiệu thứ ba. Số mũ chọn trên bộ phát triển: SAM ViT-B `a=2.0, g=0.4`; SAM 2.1 Hiera-L `a=1.3, g=1.3`; UnSAMv2 `a=0.8, g=0.1`. SAM 2.1 Hiera-B+ và UnSAMv2+ dùng lại số mũ của hệ cùng họ cũng tốt. Trên 30 trường hợp (hệ và bộ kiểm tra) chỉ chấm bằng quy tắc này sau khi số mũ đã khoá, quy tắc này hơn hai tín hiệu của hệ ấy ở 29, trung bình 3,5 điểm IoU (khoảng tin cậy 95 % tính cả hạt giống lẫn ảnh: 2,9 đến 4,1); trên cả 45 trường hợp hơn ở 42. Nói cho công bằng: một bộ giải mã mặt nạ bình thường học từ cùng video, dùng độ trùng với đáp án của nó làm tín hiệu thứ ba, cũng thêm gần bằng (3,1 trên 30 trường hợp ấy). Phần lớn cái LIGH cho mượn là tín hiệu chuyển động; LIGH thì có sẵn cả đáp án, đáp án khác và câu hỏi từ cùng một niềm tin.

Khi nào nên dùng: khi cần vùng *chuyển động cùng nhau* (SpelkeBench, FBMS, clip chuyển động, DAVIS) và cả trên GrabCut, Berkeley, SBD, bộ phận của PartImageNet. Chỉ theo V một mình thì chỉ chắc có ích cho SAM ViT-B. Đừng dùng khi cần khoanh mọi thứ trong ảnh như COCO: ở đó nó hại rõ UnSAMv2 và UnSAMv2+. Nếu bạn có nhãn chuyển động và học lại được đầu chấm điểm của hệ kia thì cách đó chọn một mình gần bằng V (đã thử với SAM ViT-B và SAM 2.1; bài, mục 4.3 và phụ lục). Nhưng trong dòng cuối đừng thay độ tự tin gốc bằng đầu học lại: với SAM ViT-B hai cách ngang nhau, với SAM 2.1 cách thay kém hơn (trung bình chín bộ 71,7 so với 72,7). V cạnh độ tự tin gốc của hệ là cách tốt nhất ở cả hai hệ.

Với bộ giải mã mặt nạ học từ cùng video (12 mặt nạ cho mỗi cú chọc), để V chọn trong 12 mặt nạ ấy tốt hơn để bộ giải mã tự chọn trên SpelkeBench, FBMS và DAVIS, và tốt hơn cả đáp án của chính LIGH trên SpelkeBench và FBMS; chỉ trên clip chuyển động thì cách tự chọn của bộ giải mã hơn (phụ lục của bài).

## Dùng phần quyết định cho mô hình khác

Một mô hình phân đoạn theo cú chọc thường trả về vài mặt nạ lồng nhau (cả vật, bộ phận, chi tiết) kèm IoU dự đoán. Phần quyết định của LIGH không cần học nên dùng lại được ngay:

```python
import sys; sys.path.insert(0, 'code')     # chạy từ thư mục gốc
from decisions import Belief, nestedness
nestedness(cac_mat_na)                     # gần 1 thì các quy tắc dưới đây áp dụng được
tin = Belief(cac_mat_na, cac_iou_du_doan)  # danh sách mảng bool H x W, và một điểm số cho mỗi mặt nạ
tin.best()                                 # nên đưa mặt nạ nào
cau = tin.question()                       # nên hỏi về điểm ảnh nào; None nếu không câu trả lời nào giúp thêm
if cau: tin.reply(cau.xy, yes=True)
```

## Dùng giá trị dự đoán thế nào cho đúng

- `value` là IoU kỳ vọng khi đích là *thứ chuyển động cùng điểm chọc trong video*. Trên mặt nạ do người vẽ, nó thường cao hơn thực tế.
- Hãy dùng nó để so các đáp án với nhau. Đừng đọc nó như xác suất đúng.
