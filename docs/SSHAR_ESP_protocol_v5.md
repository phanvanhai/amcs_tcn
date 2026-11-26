# SSHAR ESP: protocol đối sánh với WiFormer v5

File này cố định cách chia dữ liệu, số lớp, thiết lập train và định dạng kết quả để AMCS-TCN (và mọi
baseline khác) **so sánh được trực tiếp** với WiFormer v5 (repo `wiformer`, nhánh `wiformer_v5`).
Nó thay cho [SSHAR_ESP_protocol.md](SSHAR_ESP_protocol.md) (7:1:2, 8 lớp, 5 case cũ) và mục 4 của
[kaggle_run_convention.md](kaggle_run_convention.md). Hai file cũ chỉ còn để tham khảo.

Tham chiếu code phía WiFormer: `datasets.py` (`SSHAR_ALL_SUBJECTS`, `SSHAR_USER_PAIRS`,
`sshar_user_folds`, `sshar_user_split_of`, `SSHAR_LABEL_MAP`), `train.py`, `summarize_folds.py`.

**Đã triển khai cho AMCS-TCN ở nhánh `sshar_esp_v5`:** `datasets/csi_dataset.py` (cùng tên hằng số và
hàm như trên), `config.py` (`DATASETS['SSHAR_ESP']`), `trainer.py` (`checkpoint_tie`,
`accuracy_actions`, cột `subject`/`file`), `run_all.py` (tên run, thư mục `test/`), và
`summarize_folds.py` riêng của repo này (không cần repo WiFormer). Cell Kaggle: [../kaggle.txt](../kaggle.txt).
Cách chia theo lần lặp (`--split repeat`) đã bỏ.

## Tóm tắt thay đổi so với code cũ (nhánh `sshar_esp`)

| Mục | Code cũ (AMCS-TCN) | Theo protocol v5 |
|---|---|---|
| Tỉ lệ chia | 7:1:2 (4480 / 640 / 1280) | **6:2:2 (3840 / 1280 / 1280)** |
| Cross-user | 5 case cũ (`--user_case`, val 1 người) | **5-fold theo cặp người** (mục 2), val 2 người |
| Số lớp | 8 (`act - 1`) | **7**: nằm im + phòng trống gộp thành "tĩnh" (mục 3) |
| Dừng sớm | patience 10 | **tắt** (chạy đủ 100 epoch), mục 4 |
| Chọn checkpoint | val acc tốt nhất | giữ nguyên, nhưng hoà thì lấy **epoch sớm nhất** (mục 4) |
| Thước đo chính | accuracy 8 lớp | **accuracy 6 hành động**, phụ: accuracy 7 lớp (mục 5) |
| Kết quả | `results/<RUN>/AMCS_TCN_FC/seed_42/...` | thêm `test/predictions.csv` theo đúng định dạng mục 6 |

## 1. Dữ liệu

| Mục | Giá trị |
|---|---|
| Thư mục | `sshar_amp_interp/room_02/esp/rx_{00,01,02}/subject_ZZ/amp_actAA_posBB_dirCC_repDD.npy` |
| Phòng | **chỉ `room_02`**. `--data_path` trỏ tới thư mục **chứa** `room_02` và không chứa `room_01` |
| Người | 10 người: `01, 02, 03, 04, 09, 10, 11, 12, 13, 14` |
| Một mẫu | 3 file cùng tên ở 3 receiver, mỗi file `(1, 56, 1000)` float32 -> `(3, 56, 1000)` |
| Tổng | 10 người × 8 hành động × 80 bản ghi = **6400 mẫu** |

Bộ dữ liệu local `CodeForPaper/benchmark/data/sshar_amp_interp` có cả `room_01` (người 01..10, gồm cả
05..08 không thuộc protocol). Nếu đọc cả hai phòng, người 05..08 sẽ bị xếp vào train và số mẫu sai
(8960 / 2560 / 1280). AMCS-TCN chỉ đọc các phòng trong `fmt_kwargs['rooms'] = ['room_02']` và báo lỗi
nếu gặp người ngoài danh sách 10 người, nên `--data_path` trỏ thẳng vào `sshar_amp_interp` cũng được.
Mô hình khác không có bộ lọc phòng thì tạo một thư mục chỉ chứa `room_02` (vd. junction
`mklink /J <thư mục mới>\room_02 <...>\sshar_amp_interp\room_02`). Trên Kaggle, dataset chỉ có `room_02`.

## 2. Chia train / val / test: cross-user 5-fold, 6:2:2

10 người ghép thành 5 cặp cố định. **Fold f: test = cặp f, val = cặp (f + 1) mod 5, train = 6 người
còn lại.** Mỗi người được test đúng một lần và làm val đúng một lần.

| Fold | Train (6 người) | Val (2 người) | Test (2 người) |
|---|---|---|---|
| 0 | 01, 03, 04, 09, 11, 12 | 02, 10 | 13, 14 |
| 1 | 01, 04, 09, 12, 13, 14 | 03, 11 | 02, 10 |
| 2 | 02, 04, 10, 12, 13, 14 | 01, 09 | 03, 11 |
| 3 | 02, 03, 10, 11, 13, 14 | 04, 12 | 01, 09 |
| 4 | 01, 02, 03, 09, 10, 11 | 13, 14 | 04, 12 |

```python
SSHAR_ALL_SUBJECTS = [1, 2, 3, 4, 9, 10, 11, 12, 13, 14]
SSHAR_USER_PAIRS = [(13, 14), (2, 10), (3, 11), (1, 9), (4, 12)]

def sshar_user_folds(fold=0):
    test = list(SSHAR_USER_PAIRS[fold])
    val = list(SSHAR_USER_PAIRS[(fold + 1) % 5])
    train = [s for s in SSHAR_ALL_SUBJECTS if s not in test + val]
    return train, val, test

def sshar_user_split_of(subject_id, fold=0):
    _, val, test = sshar_user_folds(fold)
    return 'test' if subject_id in test else 'val' if subject_id in val else 'train'
```

Số mẫu phải ra ở mọi fold: **train 3840 / val 1280 / test 1280**. Theo 7 lớp: mỗi lớp hành động
480 / 160 / 160, lớp tĩnh 960 / 320 / 320.

Một bản ghi (cả 3 receiver) luôn nằm trọn trong một tập. Không xáo trộn rồi chia theo mẫu.

## 3. Nhãn: 7 lớp

| Lớp | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Tên | sit_down | stand_up | pick_up | fall | walk | run | static |
| act trong tên file | 01 | 02 | 03 | 04 | 06 | 07 | **05 và 08** |

```python
SSHAR_LABEL_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 6: 4, 7: 5, 5: 6, 8: 6}   # act -> lớp
```

Lý do: nằm im (act05) và phòng trống (act08) gần như không phân biệt được về tín hiệu và không phải mục
tiêu; chúng được gộp thành lớp "không có hành động". Lớp tĩnh gấp đôi các lớp khác (2:1), **giữ nguyên
phân bố, không dùng class weight** (`class_weights: None`) để giống WiFormer v5.

Ở `config.py`: `labels` của `fmt_kwargs` không còn là ánh xạ `act - 1`, `class_names` là 7 tên ở bảng trên,
`num_classes = 7`.

## 4. Thiết lập train

| Thiết lập | Giá trị |
|---|---|
| Batch size | 32 |
| Epochs | **100, chạy đủ** (không dừng sớm: `--patience 0`) |
| Optimizer, learning rate | theo bài gốc: Adam, lr 0.001 |
| LR scheduler, augmentation, tiền xử lý, chuẩn hoá | của riêng mô hình (AMCS-TCN: StepLR(20, 0.5), nhiễu Gaussian 0.02); ghi rõ trong báo cáo |
| Chọn checkpoint | val accuracy (7 lớp) **cao nhất**; nếu hoà, giữ **epoch sớm nhất** (chỉ lưu khi val acc **lớn hơn hẳn** mức tốt nhất trước đó) |
| Seed | 42 |
| Thống kê chuẩn hoá (nếu có) | chỉ tính trên tập **train** của fold đó |

Vì sao tắt dừng sớm: WiFormer v5 chạy đủ 100 epoch (cosine, chọn checkpoint theo val). Dùng cùng số epoch
để không mô hình nào bị thiệt vì dừng sớm khi val dao động (khi chia theo người val dao động mạnh).

Luồng mỗi lần chạy: train trên train → chọn checkpoint theo val → đánh giá checkpoint đó trên **test**
(kèm kết quả val của cùng checkpoint).

## 5. Thước đo

Tính trên tập test, từ cùng một lần dự đoán 7 lớp (không train lại):

| Thước đo | Cách tính | Vai trò |
|---|---|---|
| **Accuracy 6 hành động** | chỉ các mẫu có nhãn thật 0..5 (960 mẫu); dự đoán ra "tĩnh" tính là **sai** | **chính** |
| Accuracy 7 lớp | tất cả 1280 mẫu | phụ |
| F1 macro (7 lớp) | trung bình macro | phụ |

Báo cáo qua 5 fold: **trung bình ± độ lệch chuẩn** (ddof = 1). So sánh với WiFormer bằng **McNemar
trên toàn bộ dự đoán gộp của 5 fold** (4800 mẫu hành động), làm bằng `summarize_folds.py` (mục 6).

## 6. Định dạng kết quả để so cặp với WiFormer v5

`summarize_folds.py` (repo này, và bản cùng tên ở repo `wiformer`) tìm các thư mục tên
**`sshar_esp_user_c{fold}_{tên}`** ở mọi độ sâu dưới `--root` và đọc **`<thư mục>/test/predictions.csv`**.
Với AMCS-TCN, thư mục run chính là thư mục này:

```
<results>/sshar_esp_user_c{fold}_amcs_tcn/test/predictions.csv
```

Định dạng `predictions.csv` (cột bắt buộc `true`, `pred`; nhãn theo mục 3):

```
sample,true,pred,subject,file
0,0,0,13,amp_act01_pos01_dir00_rep01.npy
1,0,1,13,amp_act01_pos01_dir00_rep02.npy
...
```

AMCS-TCN ghi thêm các cột `correct`, `p_<lớp>` (xác suất softmax) sau 5 cột trên.

**Thứ tự mẫu trong tập test phải giống hệt WiFormer**, vì McNemar so từng mẫu theo vị trí:

1. người tăng dần (`subject_13` rồi `subject_14`, theo thứ tự tên thư mục),
2. trong mỗi người, tên file tăng dần (`sorted()` theo tên file của `rx_00`),
3. không xáo trộn khi đánh giá (`shuffle=False`).

`summarize_folds.py` sẽ báo lỗi nếu nhãn thật của hai mô hình lệch nhau ở cùng vị trí. Hai cột
`subject`, `file` không bắt buộc nhưng nên có, để kiểm tra thứ tự khi cần.

Ví dụ, sau khi có đủ 5 fold:

```
python summarize_folds.py --root results                                  # chỉ AMCS-TCN
python summarize_folds.py --root <thư mục chứa kết quả WiFormer và AMCS-TCN> --variants full amcs_tcn
```

Script của repo này in từng fold (acc 6 hành động, acc 7 lớp, F1 macro), mean ± std (ddof = 1), kết quả
trên dự đoán gộp, và McNemar exact hai phía từng cặp variant (6 hành động và 7 lớp); báo lỗi nếu nhãn
thật hoặc `subject`/`file` của hai mô hình lệch nhau ở cùng vị trí.

## 7. Checklist

Trạng thái của AMCS-TCN (nhánh `sshar_esp_v5`):

- [x] Chỉ đọc `room_02`; đủ 3 receiver cho mỗi bản ghi (thiếu file ở receiver nào thì báo lỗi)
- [x] Chia theo mục 2; fold 0..4 chọn bằng `--user_case`; số mẫu 3840 / 1280 / 1280 (đã kiểm tra cả 5 fold trên dữ liệu local)
- [x] 7 lớp theo `SSHAR_LABEL_MAP`; `class_weights: None`
- [x] Batch 32, 100 epoch đủ (patience mặc định 0), Adam lr 0.001, seed 42
- [x] Checkpoint theo val acc cao nhất, hoà thì giữ epoch sớm nhất (`checkpoint_tie: 'earliest'`)
- [x] Thống kê chuẩn hoá chỉ từ train của fold (`minmax`: min/max của tập train)
- [x] Ghi `sshar_esp_user_c{fold}_amcs_tcn/test/predictions.csv`, đúng thứ tự mẫu ở mục 6
- [x] Báo cáo accuracy 6 hành động (chính), accuracy 7 lớp, F1 macro; trung bình ± std qua 5 fold (`summarize_folds.py`)
