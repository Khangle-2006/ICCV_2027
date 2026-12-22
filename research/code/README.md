# Mã nghiên cứu của LIGH, vòng 5

Đây là mã đã dùng để huấn luyện, chọn cấu hình và chấm mọi con số trong bản thảo. Ai chỉ cần dùng mô hình thì xem `../../code/ligh.py`.

Mọi script nằm chung một thư mục và nhận thư mục làm việc `WORK` làm tham số đầu tiên (nơi để nhãn chuyển động và kết quả). Đặt biến môi trường `LIGH_BIG` tới một thư mục trên ổ lớn có:

- `weights/`: backbone đóng băng (`dinov3_vitsplus16.safetensors`, …)
- `dl/`: các bộ test tải về; mỗi tệp nén giải nén vào `dl/<bộ>/x/` (ví dụ `dl/grabcut/x/GrabCut`, `dl/sbd/x/benchmark_RELEASE`, `dl/fbms/x/Testset`)
- `data/`, `out/`, `log/`: nhãn chuyển động của clip, mô hình đã học, nhật ký

`paths.py` chỉ định nghĩa thư mục này, thư mục mã và thư mục gốc. Cấu hình đã khoá dùng `CAP=256` (ảnh thu về cạnh dài 256 px trước khi vào mạng); đặt biến này cho mọi lệnh bên dưới. Ngoài `torch`, `timm`, `numpy`, `opencv-python` còn cần `scipy`, `h5py`, `matplotlib`, `torchvision`, `Pillow` và chương trình `ffmpeg`.

## 0. Các tệp trong `WORK` mà thư mục này không có

Đây là đúng bản mã đã chạy, không phải một gói dựng lại từ đầu: nhiều script đọc các tệp trong `WORK` do vòng 3 và 4 để lại.

| Tệp trong `WORK` | Dùng cho | Dựng lại bằng |
|---|---|---|
| `r4/k400/pN_meta.npz`, `pN_flow.npy`, `pN_img.npy`, `pN_cells.pt` | nhãn chuyển động để học (p0–p5) và bộ chuyển động giữ kín (p6–p7) | `k400_motion.py`, rồi `make_cells.py` (mục 1) |
| `torch_home/hub/checkpoints/raft_small_C_T_V2-01064c6d.pth` | RAFT-small của `torchvision` | `torchvision` tải về |
| `data/spelke_bench.h5` | SpelkeBench | trang của SpelkeBench |
| `r5/spelke_split.npz` | 147 ảnh SpelkeBench đã dùng lúc phát triển và 400 ảnh còn lại | cột `developed on` của `results/spelkebench_images.csv` (đoạn mã dưới) |
| `r5/rev/evalcode/davis345_match.npz` | clip của từng khung DAVIS-345: khoảng tin cậy lấy mẫu lại theo 50 clip; 137 khung từ clip chưa bộ phát triển nào dùng | `results/davis345_clips.csv` |
| `r4/out/cocodev_raw.npz`, `r4/coco/val2017.zip` | 800 ảnh COCO val2017 của bộ phát triển, bị loại khỏi lượt rút COCO panoptic giữ kín | `results/coco_dev_images.csv`; ảnh và nhãn panoptic từ trang của COCO |
| `r4/out/{spelke_dev,coco_dev,pix_spelke_dev,pix_coco_dev}.npz`, `r4/looks/`, `r3work/data/DAVIS`, `r3work/data/feat` | ba bộ phát triển: SpelkeBench, COCO, phần train của DAVIS (`ev.py` của vòng 3 đọc DAVIS từ `KK_ROOT`, mặc định `WORK/r3work`) | chưa phát hành; xem mục 2 để học không cần chúng |
| `data/dinov2_vits14_reg4.safetensors` | backbone DINOv2, chỉ dùng lúc sàng lọc | `timm` |

Chạy từ thư mục gốc của kho để dựng `r5/spelke_split.npz`:

```python
import csv, numpy as np
r = {x['image']: x['developed on'] == '1' for x in csv.DictReader(open('results/spelkebench_images.csv'))}
key = np.array(sorted(r)); np.savez('WORK/r5/spelke_split.npz', dev=np.array([r[k] for k in key]), key=key)
```

`seal.py` và `sealpick.py` chạy các script qua `WORK/r4/gpy` (chỉ là `CUDA_VISIBLE_DEVICES=1 taskset -c CPUS python -I -B`, kèm giới hạn số luồng) hoặc `WORK/gvenv/bin/python`, và hỏi bộ nhớ trống của GPU số 1 (máy dùng chung); trên máy khác phải sửa các chỗ ấy.

## 1. Nhãn chuyển động

| Lệnh | Việc |
|---|---|
| `k400_motion.py WORK CLIPDIR WORK/r4/k400/pN` | dòng quang học RAFT-small quanh hai khung của mỗi clip; `CLIPDIR` chứa đúng 1.000 clip của phần pN ghi trong `results/k400_parts.csv` (p0–p5 để học, p6–p7 là bộ chuyển động giữ kín) |
| `k400_extract.py` | bản trước của lệnh trên, lưu thêm token DINOv2 |
| `make_cells.py WORK PHẦN` | gom thành token, tính bằng chứng "đi cùng điểm chọc" |

Mã nhóm (`group`) của bộ chuyển động giữ kín trong `results/*motion_test*.csv` là 100000 × phần + số thứ tự clip trong phần ấy.

## 2. Huấn luyện (mỗi hạt giống dưới một giờ trên GPU 16 GB)

```
train9.py WORK "R_full:extra=1,share=1,clicks=3,cp=.4,lam=0" --backbone dinov3_sp --extra 5+8 --beta 25 --steps 2400 --ev 2400 --seed 0
KEEP=1 SAVE=1 stage9.py WORK R_full_s0 0 A_s0 "full:loss=focus,lam=0,two=0,wi=0"
dec9.py WORK dec_s0 --backbone dinov3_sp --extra 5+8 --multi 3 --trunk 3 --layers 5 --steps 4800 --seed 0
```

Dòng đầu học lò xo và bộ đọc của một lần nhìn, dòng thứ hai học các lớp so nhiều lần nhìn, dòng thứ ba là hệ đối chứng kiểu bộ giải mã mặt nạ. Bản cắt bỏ dùng thêm `curves=0`, `content=0` hoặc `fix=1` ở dòng đầu. Kết quả bước hai (`A_s0_full.pt`) chính là `final_s0.pt` trong các lệnh sau. Cả ba lệnh chấm trên ba bộ phát triển (mục 0); không có chúng thì thêm `--sets ''` vào dòng một và dòng ba, đặt `DEVSETS=` trước dòng hai.

## 3. Chấm

| Lệnh | Bảng |
|---|---|
| `official.py WORK R_full_s0 final_s0 all` | SpelkeBench, thước đo chính thức |
| `score9.py WORK R_full_s0 final_s0 BỘ` | một cú chọc: COCO panoptic, PartImageNet, FBMS, clip để riêng |
| `noc.py WORK R_full_s0 final_s0 BỘ 20` | mô phỏng cú chọc: GrabCut, Berkeley, SBD, DAVIS |
| `ask9.py WORK R_full_s0 final_s0 BỘ 3` | câu hỏi có/không |
| `rule_one.py`, `dec_one.py`, `sam_one.py`, `sam_lig.py` | cùng các bộ đó cho hai hệ đối chứng, cho SAM, và cho SAM khi LIGH chọn trong ba mặt nạ của nó |
| `seal.py` | gọi các script trên đúng một lần cho mỗi bộ giữ kín, bằng bản mã đã đóng băng |

Bộ giữ kín chỉ mở khi đặt `SEALED=open`. Cấu hình, thước đo và bộ chấm được viết ra trước khi chấm, trong tệp ghi trước (chưa đưa lên kho này).

## 4. Ai đặt điểm dừng cho hệ khác

Cần mã và trọng số chính thức của SAM, SAM 2.1 và UnSAMv2; đường dẫn tới chúng nằm ở đầu `prop2.py` và `sam_one.py`.

| Lệnh | Việc |
|---|---|
| `prop2.py` | hệ kia vẽ mặt nạ cho từng cú chọc; giữ lại mặt nạ, IoU thật và độ tự tin của nó |
| `chain9m.py` | niềm tin và đáp án của LIGH, của bản lan không học và của bộ giải mã cho đúng các cú chọc đó |
| `pick9.py` | IoU kỳ vọng của từng mặt nạ theo từng niềm tin |
| `pick_sum.py`, `pick_area.py`, `pick137.py` | bảng so các cách chọn, kèm khoảng tin cậy; chọn chỉ theo cỡ; tách DAVIS thành khung cũ và khung mới |
| `nestmask.py` | mặt nạ của hệ kia có lồng nhau không |
| `askmask.py`, `askmask_json.py` | câu hỏi có/không về mặt nạ của hệ kia |
| `member_chain.py`, `member_sum.py` | niềm tin có đúng không, từng vòng một |
| `sealpick.py` | gọi các lệnh trên đúng một lần cho mỗi bộ giữ kín |

## 5. Phân tích trên bộ phát triển

| Lệnh | Việc |
|---|---|
| `belief9.py`, `looks9.py`, `several9.py` | niềm tin, thứ tự nhìn, nhiều đáp án |
| `calib9.py`, `err9.py`, `ceil9.py` | độ đúng của giá trị, kiểu lỗi, trần khi học thêm từ mặt nạ người vẽ |
| `decide.py`, `rule_pick.py`, `beta9.py` | cách chọn điểm dừng khác, ngưỡng của hệ không học, độ cứng lò xo cho từng backbone |
| `caution.py`, `bleed2.py`, `share.py`, `detail1.py` | bốn lựa chọn nhỏ, đã ghi lại trước khi chấm (tệp ấy chưa đưa lên kho này): giá trị đưa ra sau các câu trả lời; bước điểm ảnh được vượt khỏi vùng bao xa; IoU sau 1–5 cú chọc so với mô hình đầu; cỡ ảnh đưa vào mạng |
| `dec_ask.py` | các quy tắc quyết định chạy trên mặt nạ của bộ giải mã đối chứng |
| `bysize9.py`, `detail_ci.py` | COCO theo cỡ vùng; ảnh hưởng của cỡ ảnh đưa vào mạng |
| `clickwrong.py`, `askknown.py` | hai phép thử để hiểu lỗi: cú chọc cũng nói đáp án vừa đưa là sai; chỉ hỏi về điểm đã biết nhãn |
| `cost9.py` | thời gian và bộ nhớ |
| `beltest9.py`, `decprop.py` | niềm tin có đúng không, từng cú chọc một; mười hai mặt nạ của bộ giải mã đối chứng |
| `pick_combo.py`, `combo_sum.py`, `combo_split.py`, `combo_parts.py`, `combo_seeds.py`, `third_tab.py` | điểm dừng của LIGH làm tín hiệu thứ ba cạnh độ tự tin và diện tích (V·Q^a·A^γ so với Q·A^γ), đủ 45 cặp hệ × bộ, bảng phụ lục |
| `pick_rival.py`, `pays.py`, `buys.py`, `buys_sum.py` | niềm tin mua được gì: mỗi quyết định so với cách đơn giản nhất không cần niềm tin |
| `stops_classic.py`, `classic_sum.py`, `classic_more.py`, `classic_dev.py` | các quy tắc dừng cổ điển (Otsu, độ dẫn nhỏ nhất, chỗ tụt mạnh nhất) cho bản lan không học |
| `decpick_dev.py`, `decpick_rule.py`, `decpick_off.py`, `decstop_tab.py` | bộ giải mã vẽ, LIGH đặt điểm dừng: thử trên bộ phát triển; luật đã ghi trước, chấm một lần trên bốn bộ kiểm tra; điểm chính thức trên SpelkeBench; bảng |
| `seeds10.py`, `seeds10_combo.py`, `seeds_tab.py` | mười hạt giống: điểm từng hạt, khoảng tin cậy theo hạt và ảnh, tín hiệu thứ ba qua mười hạt, bảng |
| `sam_tokens.py`, `sam_refit.py`, `refit_combo.py`, `refit_tab.py` | học lại đầu chấm điểm của SAM bằng nhãn chuyển động của ta, rồi so với điểm dừng của LIGH |
| `fig_*.py`, `dump_fig.py` | vẽ hình |
| `check_*.py` | kiểm tra các mệnh đề bằng số học chính xác hoặc duyệt hết |

## 6. Số, bảng kết quả, trọng số

| Lệnh | Việc |
|---|---|
| `so_lieu9.py WORK` | gom mọi tệp kết quả trong `$LIGH_BIG/out` thành các số trong bản thảo và báo cáo; không có số nào được chép tay từ kết quả của chính dự án |
| `results9.py WORK OUTDIR` | các bảng CSV trong `results/` từ các tệp đã chấm |
| `index9.py WORK OUTDIR` | ba bảng chỉ mục trong `results/`: clip của từng khung DAVIS-345, clip Kinetics của từng phần, ảnh COCO của bộ phát triển |
| `CAP=256 export9.py WORK R_full_s0 final_s0 ligh_s0.pt` | tệp trọng số cho `code/ligh.py`, kèm phép kiểm (trên một bộ phát triển) rằng hai bản cho cùng đáp án |

Hai tệp mang tên khác lúc đọc: `click_ci.py` ghi `click_ci.json`, đọc là `out/click_told.json`; `decpick_rule.py` ghi `decpick_012.json`, đọc là `out/decpick.json`.
