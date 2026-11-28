# Quy ước chạy trên Kaggle (SSHAR ESP, protocol v5)

Mọi mô hình trong benchmark chạy trên Kaggle theo **cùng bộ biến cấu hình, cùng tham số dòng lệnh, cùng
tên run và cùng cấu trúc kết quả**. Như vậy kết quả của các mô hình đặt cạnh nhau là so sánh được ngay.
Cách chia dữ liệu, số lớp, thiết lập train và thước đo: [SSHAR_ESP_protocol_v5.md](SSHAR_ESP_protocol_v5.md).
Note này chỉ quy định cách gọi.

Cell đầy đủ để dán vào Kaggle (AMCS-TCN): [../kaggle.txt](../kaggle.txt).

## 1. Bộ biến cấu hình (đầu cell)

| Biến | Giá trị | Ý nghĩa |
|---|---|---|
| `DATA_PATHS` | dict `{'sshar_esp': ..., 'ut_har': ...}` đường dẫn dataset trên Kaggle | chỉ dùng `DATA_PATHS['sshar_esp']`: thư mục một phòng (chứa `esp/rx_00..02`; nếu `esp/` nằm sâu hơn thì tự tìm); `ut_har` để đồng bộ với các repo khác |
| `FOLDS` | danh sách fold, vd. `[0]` hoặc `[0, 1, 2, 3, 4]` | fold cross-user (mục 3); mỗi fold là một run |
| `FILTERS` | `"none"` hoặc tên bộ lọc | tiền xử lý riêng của mô hình; mô hình nào không có thì bỏ |
| `NORMALIZE` | `"minmax"` (mặc định) \| `"zscore_sample"` \| `"zscore_rx"` (= WiFormer v5) \| `"none"` | chuẩn hoá riêng của mô hình; mô hình nào không có thì bỏ. Khác biệt giữa các chế độ: `docs/normalization_note.md` |

Thiết lập cố định, **không đổi trong cell**: chia 6:2:2 theo người, 7 lớp, batch 32, 100 epoch chạy
đủ (không dừng sớm), Adam, LR theo bài gốc, chọn checkpoint theo val accuracy (hoà thì giữ epoch sớm
nhất), **một seed: 42**. Nếu buộc phải đổi (vd. hết bộ nhớ GPU phải giảm batch), truyền thêm tham số
tương ứng và ghi rõ trong báo cáo; tên run sẽ có thêm hậu tố (mục 2).

Mỗi run: train trên train → chọn checkpoint theo val → đánh giá checkpoint đó trên **test**, kèm kết
quả val của cùng checkpoint.

## 2. Tên run (giống WiFormer v5)

```
sshar_esp_user_c{fold}_{variant}
```

`variant` là tên mô hình viết thường (AMCS-TCN: `amcs_tcn`), cộng hậu tố cho mỗi thiết lập khác chuẩn:

| Thiết lập khác chuẩn | Hậu tố | Ví dụ |
|---|---|---|
| có bộ lọc | `_<các bộ lọc nối bằng ->` | `amcs_tcn_lowpass-hamming-kalman` |
| `--normalize zscore_sample` / `zscore_rx` / `none` | `_zscore` / `_zscore_rx` / `_nonorm` | `amcs_tcn_zscore_rx` |
| `--time_steps N`, `--epochs N`, `--batch_size N`, `--lr X`, `--patience N` | `_tN`, `_eN`, `_bN`, `_lrX`, `_pN` | `amcs_tcn_b16` |
| seed khác 42 | `_sN` | `amcs_tcn_s3407` |

Ví dụ: `sshar_esp_user_c0_amcs_tcn`. Mọi thứ sau `c{fold}_` là tên variant mà `summarize_folds.py` dùng
để gom 5 fold của cùng một cấu hình.

## 3. Năm fold cross-user (6:2:2)

Fold f: test = cặp f, val = cặp (f + 1) mod 5, train = 6 người còn lại. Fold nào cũng ra
**train 3840 / val 1280 / test 1280**.

| Fold | Train (6 người) | Val (2 người) | Test (2 người) |
|---|---|---|---|
| 0 | 01, 03, 04, 09, 11, 12 | 02, 10 | 13, 14 |
| 1 | 01, 04, 09, 12, 13, 14 | 03, 11 | 02, 10 |
| 2 | 02, 04, 10, 12, 13, 14 | 01, 09 | 03, 11 |
| 3 | 02, 03, 10, 11, 13, 14 | 04, 12 | 01, 09 |
| 4 | 01, 02, 03, 09, 10, 11 | 13, 14 | 04, 12 |

## 4. Tham số dòng lệnh mà script train của mỗi mô hình phải nhận

| Tham số | Giá trị | Ghi chú |
|---|---|---|
| `--data_path` | thư mục một phòng (chứa `esp/rx_00..02`) | đưa thư mục cha cũng được: tự tìm thư mục chứa `esp/` |
| `--user_case` | `0`..`4` | fold, mặc định `0` |
| `--results_dir` | thư mục gốc kết quả | trên Kaggle dùng `results` |
| `--run_name` | tên run (mục 2) | bỏ trống thì script tự đặt theo mục 2 |
| `--batch_size`, `--epochs`, `--lr`, `--patience`, `--seeds` | ghi đè thiết lập chuẩn | chỉ dùng khi buộc phải đổi, và ghi vào báo cáo |

AMCS-TCN (`run_all.py`) nhận thêm `--dataset SSHAR_ESP`, `--filters`, `--normalize`, `--time_steps`.

## 5. Cấu trúc kết quả

```
results/sshar_esp_user_c{fold}_{variant}/
  summary.txt        # cấu hình (fold, người từng tập, số mẫu, ...) + acc 6 hành động / acc 7 lớp / P / R / F1
  summary.csv, config.json, environment.json
  best.pth, history.csv, curve.png       # history: mỗi epoch train loss/acc, val loss/acc, is_best
  test/
    predictions.csv  # sample,true,pred,subject,file,... (thứ tự protocol v5 mục 6)
    metrics.json     # accuracy_actions (chính), accuracy, precision, recall, f1 (macro), best_epoch, ...
    cm.png, cm_normalized.png, confusion_matrix.csv, per_class_metrics.csv, classification_report.txt
  val/               # cùng các file như test/, đo trên val (cùng checkpoint)
```

Tối thiểu mỗi mô hình phải có `test/predictions.csv` (đúng định dạng và thứ tự mẫu ở protocol v5 mục 6),
`summary.txt`, `history.csv`, `curve.png` và confusion matrix.

Gộp 5 fold (mean ± std ddof=1, kết quả gộp, McNemar khi có từ hai mô hình):

```
python summarize_folds.py --root results                       # mọi variant tìm thấy
python summarize_folds.py --root <thư mục> --variants amcs_tcn full --out folds.csv
```

## 6. Log cần kiểm tra

Trong log, kiểm tra hai dòng sau trước khi để chạy tiếp (AMCS-TCN; mô hình khác nên in thông tin tương đương):

```
👥 Split user fold 0 | train: 01, 03, 04, 09, 11, 12 | val: 02, 10 | test: 13, 14
📦 sizes: {'train': 3840, 'val': 1280, 'test': 1280} | ...
```

Nếu số mẫu khác, script in `WARNING: split sizes ... != protocol ...`.

## 7. Ghi chú

- Nếu báo `CUDA out of memory`: thêm `--batch_size 16` (tên run thêm `_b16`) và ghi lại trong báo cáo.
- Một phiên Kaggle tối đa 12 giờ. Nếu không đủ cho 5 fold, chia `FOLDS` ra nhiều phiên; mỗi fold là
  một run riêng nên không ghi đè nhau. Tải các file zip về một thư mục rồi chạy `summarize_folds.py`.
- Clone vào `/kaggle/working` để kết quả còn lại sau khi phiên kết thúc.
