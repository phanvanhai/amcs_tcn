# AMCS-TCN: báo cáo trạng thái tái lập và thí nghiệm (để bàn giao)

Tài liệu này dành cho một phiên Claude khác tiếp tục công việc. Nó tóm tắt mục tiêu, cấu trúc repo, các
quyết định triển khai (và lý do), protocol đánh giá, kết quả đã có, nhận xét và các việc còn mở.
Cập nhật lần cuối: 2026-11-28, nhánh `sshar_esp_v5` (commit `dbf5285` trở về sau).

---

## 0. Quy tắc làm việc với người dùng (bắt buộc)

Trích từ `~/.claude/CLAUDE.md` của người dùng:

- **Không viết/sửa code, không tạo script, không chạy tính toán** khi người dùng chưa nói rõ "code đi" /
  "làm đi".
- Với mọi yêu cầu có thể dẫn tới code: **trình bày thiết kế, liệt kê file sẽ sửa và các câu hỏi cần chốt,
  rồi dừng lại chờ xác nhận**.
- Được phép đọc file, tìm kiếm, kiểm tra dữ liệu (chỉ đọc) để phục vụ thảo luận.

Sở thích khác:

- Trả lời bằng **tiếng Việt**, ngắn gọn; người dùng không thích bị hỏi lại những điều đã nói (từng phàn nàn
  "bạn mất thời gian quá").
- Cell Kaggle: viết **thẳng trong câu trả lời**, một cell đầy đủ để copy (ngoài ra repo có `kaggle.txt`).
- Không đưa email hay thông tin cá nhân của người dùng ra dịch vụ bên ngoài.
- Commit lên nhánh làm việc; push khi cell Kaggle cần code mới (người dùng clone từ GitHub trên Kaggle).

---

## 1. Mục tiêu

1. Tái lập **AMCS-TCN** (Zhang et al., *Complex & Intelligent Systems* 12:146, 2026; repo gốc
   `AMCS-TCN-by-BoYuan`) **giống tối đa code của tác giả**, trước hết trên UT-HAR. Kết quả thấp hơn bài báo
   cũng chấp nhận, miễn là trung thành với code gốc.
2. Chạy AMCS-TCN làm **baseline** trên dataset riêng của người dùng **SSHAR ESP** theo protocol chung
   (protocol v5), để so sánh trực tiếp với mô hình của người dùng là **WiFormer v5** (repo `wiformer`,
   nhánh `wiformer_v5`).
3. Cung cấp nội dung cho báo cáo: đối chiếu bài báo / code gốc / code hiện tại; bảng protocol; kết quả.

---

## 2. Repo, nhánh, môi trường

- Thư mục local: `d:\workspace\HUST\Personal\WiFi-Sensing\Code\multiview\amsc-tcn\code`
- Remote `origin`: `https://github.com/phanvanhai/amcs_tcn.git` (fork). Remote `upstream`: repo của tác giả,
  commit gốc `cc36e78`.
- Nhánh:
  - `main`: chỉ UT-HAR, sát code gốc (đã bỏ phần ESP32 để giữ "đúng như tác giả").
  - `sshar_esp`: phiên bản SSHAR **cũ** (8 lớp, chia 7:1:2, 5 case cũ, có chia theo lần lặp). Giữ để tham khảo.
  - **`sshar_esp_v5`**: nhánh hiện hành, theo protocol v5. Mọi việc mới làm ở đây.
- Kaggle: Tesla T4, torch 2.11, CUDA 13.0, Python 3.13. Một fold SSHAR (T=1000, 100 epoch) mất ~6300 s
  (~1 giờ 45 phút); 5 fold ~9 giờ, vừa một phiên 12 giờ.
- Local (Windows, không có GPU): chỉ dùng để kiểm tra loader / chạy thử vài epoch với `--time_steps 250`.
  Khi chạy Python có in tiếng Việt / emoji, đặt `PYTHONUTF8=1`. Bash heredoc chứa tiếng Việt hay bị lỗi:
  ghi script ra file trong scratchpad rồi chạy.

### Các file chính

| File | Vai trò |
|---|---|
| `models/amcs_tcn_fc.py` | mô hình AMCS-TCN đầu FC (mô hình duy nhất được dùng). `models/amcs_tcn.py` là bản GAP, không dùng |
| `datasets/csi_dataset.py` | loader `sensefi` (UT-HAR) và `sshar` (SSHAR ESP); chuẩn hoá; cache; metadata mẫu |
| `datasets/preprocess.py` | bộ lọc low-pass / Hamming / Kalman (tự viết theo mô tả bài báo) |
| `config.py` | `DATASETS` (UT_HAR, SSHAR_ESP), `TRAIN`, `PREPROCESS`, `build_config`, tham số CLI chung |
| `trainer.py` | vòng train của tác giả (Adam, StepLR, jitter, class weight), chọn checkpoint, đánh giá, ghi file |
| `run_all.py` | script chạy chính: train → chọn checkpoint theo val → test (+ val); tên run; summary |
| `main.py` | chạy một lần (ít dùng) |
| `summarize_folds.py` | gộp 5 fold SSHAR: từng fold, mean ± std (ddof=1), kết quả gộp, McNemar exact |
| `kaggle.txt` | cell Kaggle đầy đủ cho SSHAR ESP v5 |
| `docs/SSHAR_ESP_protocol_v5.md` | **protocol hiện hành** (người dùng viết, đối sánh với WiFormer v5) |
| `docs/kaggle_run_convention.md` | quy ước biến cấu hình, tên run, cấu trúc kết quả, CLI |
| `docs/SSHAR_ESP_protocol.md` | protocol **cũ**, đã đánh dấu thay thế |
| `results/` | kết quả (bị gitignore). `results/v2/` chứa 10 run v5 mới nhất |

---

## 3. Kiến trúc và trainer (giữ nguyên của tác giả)

- **AMCS-TCN (FC)**: mỗi anten một nhánh MCS + FMFA (Conv2d kernel (3,1), (5,1), (7,1) theo trục thời gian),
  hợp nhất các nhánh bằng FCA (nhân phần tử), TCN 4 tầng (dilation 1, 2, 4, 8; 64 kênh; depthwise separable;
  MaxPool; Dropout1d 0.5), đầu FC: Flatten → 256 → Dropout 0.5 → số lớp. Kích thước vào FC = 64 × ⌊T/16⌋.
- Đã sửa để nhận số anten / subcarrier / T bất kỳ (FC tính từ `time_steps`); checkpoint cũ vẫn nạp được.
- Số tham số: UT-HAR (T=250) nhỏ hơn; SSHAR T=1000: **1,422,983** (5.43 MB).
- **Trainer gốc**: Adam lr 1e-3; StepLR(step 20, gamma 0.5); nhiễu Gaussian (jitter) std 0.02 khi train;
  CrossEntropy có class weight (UT-HAR: `[1, 1, 0.8, 1, 0.8, 1.5, 2]` của tác giả); chọn checkpoint theo
  val accuracy; dừng sớm theo val acc.
- Thêm vào (không đổi hành vi gốc): `checkpoint_tie` (`'latest'` = `>=` như gốc; `'earliest'` = `>` cho
  SSHAR v5), patience ≤ 0 = tắt dừng sớm, metric `accuracy_actions`, Brier, RRMSE = √(C·BS), file
  predictions có `subject`/`file`.

---

## 4. Đối chiếu bài báo / code gốc / code hiện tại

| Hạng mục | Bài báo | Code gốc (`cc36e78`) | Code hiện tại |
|---|---|---|---|
| Mô hình | AMCS-TCN (GAP) + biến thể FC | có cả hai | chỉ dùng FC (`AMCS_TCN_FC`) |
| Data loader | không mô tả | **không có**: `main.py`/`run_all.py` import `datasets.csi_dataset.CSIDataset` nhưng repo không có thư mục `datasets/`; dữ liệu nạp từ `C:/AMCS-TCN/data/processed_csi` (đã xử lý sẵn ngoài repo) | tự viết (`csi_dataset.py`) |
| Batch / epoch / seed | batch 64 | `main.py`: batch 64, 150 epoch, seed 3407 | batch 32, 100 epoch, seed 42 (protocol chung) |
| Dataset public | không nêu tên rõ; chia ngẫu nhiên 80/20 | không có | UT-HAR theo split cố định của SenseFi |
| Tiền xử lý | low-pass → Hamming → Kalman, **không có tham số** | **không có code lọc CSI** (file `滤波算法.py` là demo lọc EMA+Kalman cho cảm biến chất lượng nước giả lập, không liên quan, không được gọi) | tự triển khai, tham số tự chọn (mục 6); mặc định **tắt** |
| Chuẩn hoá đầu vào | không nhắc | không có (chỉ có BatchNorm bên trong mạng; README rỗng) | `minmax` (min/max toàn cục của tập train, tự thêm); tuỳ chọn `zscore_sample` (mỗi subcarrier một std), `zscore_rx` (giống hệt WiFormer v5), `none` |
| Optimizer | Adam, lr 0.001, batch 64 | Adam 1e-3, StepLR(20, 0.5) | giữ; batch 32 theo protocol chung |
| Class weight | không nêu | `[1,1,0.8,1,0.8,1.5,2]` | giữ cho UT-HAR; SSHAR: không dùng |
| Augmentation | không nêu | jitter Gaussian 0.02 | giữ |
| Chọn checkpoint | không nêu | best val acc, `>=` | giữ; SSHAR v5 hoà lấy epoch sớm nhất |
| Dừng sớm | không nêu | patience 10 | UT-HAR 10; SSHAR v5 tắt (100 epoch đủ) |
| Thứ tự nhãn UT-HAR | — | chữ cái `bed, fall, pickup, run, sitdown, standup, walk` | theo SenseFi `lie_down, fall, walk, pickup, run, sit_down, stand_up` (khớp số mẫu mỗi lớp) |
| P / R / F1 | có thể là weighted | — | macro |

### 4.1 Rà soát code gốc về tiền xử lý / chuẩn hoá (commit `cc36e78`)

Đã tìm toàn bộ repo (`normaliz`, `minmax`, `mean`/`std` trên dữ liệu, `StandardScaler`, `zscore`):

- Không có bước chuẩn hoá đầu vào nào. Các `np.mean`/`np.std` trong `run_all.py` chỉ dùng để tổng hợp metric
  qua các seed.
- "Chuẩn hoá" duy nhất là **bên trong mạng**: `BatchNorm2d` ở khối hợp nhất FMFA/FCA, `BatchNorm1d` trong TCN.
  File `models/amcs_tcn(BNnorm改为Weightnorm).py` là thử nghiệm thay BatchNorm bằng WeightNorm, không được dùng.
- Không có thư mục `datasets/` (loader), dữ liệu đọc từ `processed_csi` đã xử lý offline → **bước lọc và
  chuẩn hoá (nếu có) của tác giả không được công bố**. `readme文件.txt` rỗng. `滤波算法.py` không liên quan
  (lọc EMA + Kalman cho cảm biến chất lượng nước giả lập).
- Hệ quả: mọi lựa chọn chuẩn hoá (`minmax`, `zscore_sample`, `zscore_rx`) đều là của mình, không có lựa chọn nào "đúng như
  tác giả". Câu gợi ý cho báo cáo:

  > Repo gốc không công bố data loader và bước tiền xử lý (dữ liệu được nạp từ thư mục `processed_csi` đã xử
  > lý sẵn); bài báo không đề cập chuẩn hoá. Chúng tôi dùng min-max theo thống kê tập train (giữ hình dạng tín
  > hiệu, chỉ đổi thang đo) và báo cáo thêm z-score theo từng mẫu (cùng cách với WiFormer).

### 4.2 UT-HAR được xử lý thế nào ở các nghiên cứu khác

Phần này dựa trên hiểu biết chung, **chưa đối chiếu lại với mã nguồn / bài báo**; các mục đánh dấu (?) cần
kiểm tra trước khi đưa vào báo cáo.

- **Dữ liệu gốc** (Yousefi et al., IEEE Communications Magazine 2017): Intel 5300, 1 anten phát × 3 anten thu,
  30 subcarrier mỗi cặp (90 kênh), lấy mẫu ~1 kHz; 7 hoạt động lie down, fall, walk, pick up, run, sit down,
  stand up. Bài gốc lấy biên độ, khử nhiễu PCA, trích đặc trưng tần số (STFT/DWT), phân loại bằng RF / HMM /
  LSTM (LSTM ~90%) (?).
- **SenseFi** (Yang et al., *Patterns* 2023): bản UT-HAR đóng gói `data/X_*.csv`, `label/y_*.csv` (là bản repo
  này dùng), đã cắt cửa sổ sẵn (N, 250, 90), split cố định train / val / test ~3977 / 496 / 500 (?).
  Loader UT-HAR của SenseFi:

  ```python
  data = np.load(f).reshape(len(data), 1, 250, 90)      # ảnh 1 kênh 250×90
  data_norm = (data - np.min(data)) / (np.max(data) - np.min(data))
  ```

  → min-max toàn cục **theo từng file split** (test chuẩn hoá bằng min/max của chính test, lộ nhẹ thông tin
  test); không lọc; không augmentation; 90 kênh coi như một ảnh, không tách 3 anten.
- **Các nghiên cứu sau**: phần lớn benchmark gần đây (gồm các mô hình Transformer cho WiFi HAR) dùng lại loader
  và split của SenseFi, nên cùng kiểu min-max theo từng split. Một số bài (có vẻ gồm AMCS-TCN: "chia ngẫu nhiên
  80/20") **chia ngẫu nhiên**. Vì mẫu UT-HAR là các cửa sổ cắt từ bản ghi liên tục, chia ngẫu nhiên có thể đưa
  các cửa sổ kề / chồng lấn vào cả train và test, làm accuracy cao hơn. Đây có thể là một phần lý do bài báo đạt
  98.7% còn ta đạt 97.4% với split SenseFi (chưa kiểm chứng được vì bài báo không mô tả cách chia).

| | SenseFi | Code hiện tại (UT-HAR) |
|---|---|---|
| Split | cố định train / val / test | giống |
| Chuẩn hoá | min-max, mỗi split dùng min/max riêng | min-max, mọi split dùng min/max của **train** |
| Lọc | không | không (`--filters none`) |
| Bố trí đầu vào | ảnh 1×250×90 | 3 anten × 250 × 30 (3 nhánh MCS; đã kiểm tra dữ liệu xếp theo anten: tương quan cột kề nhau gãy đúng ở 29\|30 và 59\|60) |

Khác biệt duy nhất về chuẩn hoá là nguồn min/max; trên UT-HAR min/max các split rất gần nhau nên ảnh hưởng
không đáng kể, và cách của ta tránh dùng thống kê test. Cách viết gợi ý: "chuẩn hoá min-max theo SenseFi, điều
chỉnh để chỉ dùng thống kê tập train". Nếu cần so số liệu trực tiếp với các bài dùng SenseFi, có thể thêm chế
độ chuẩn hoá theo từng split (chưa làm; là thay đổi code, cần người dùng xác nhận).

---

## 5. Chuẩn hoá

- `minmax` (mặc định): `(x - min_train) / (max_train - min_train)`, hai số vô hướng tính trên toàn bộ tập
  train của fold, áp dụng cho mọi tập. Giữ mức biên độ tuyệt đối. SenseFi chuẩn hoá mỗi tập bằng thống kê
  riêng (lộ thông tin test), nên đã đổi sang thống kê train.
- `zscore_sample`: mỗi mẫu, mỗi (anten, subcarrier), trên trục thời gian:
  `(x - mean_T) / (std_T + 1e-6)`, std không lệch (ddof=1). Xoá mức biên độ tuyệt đối. **Không** giống hệt
  WiFormer: mỗi subcarrier một std, nên mọi subcarrier về cùng thang đo (xem `docs/normalization_note.md`).
- `zscore_rx` (thêm 2026-11-28): giống hệt WiFormer v5. Trừ `mean_T` theo (anten, subcarrier), chia **một**
  std cho mỗi (mẫu, anten), tính trên mọi subcarrier và thời gian, nên giữ độ mạnh tương đối giữa các
  subcarrier. Hậu tố tên run `_zscore_rx`. Đã kiểm tra bằng số: khớp `WiFormerV5.preprocess` (sai khác ≤ 1e-6).
- `none`: giá trị thô. Lưu ý jitter 0.02 là tuyệt đối nên gần như vô tác dụng trên dữ liệu thô (UT-HAR std
  ~5.9; SSHAR biên độ ~1–57).
- Trên Kaggle chọn bằng `NORMALIZE`; tên run thêm `_zscore` / `_zscore_rx` / `_nonorm`.

## 6. Bộ lọc (tự triển khai)

`datasets/preprocess.py`, lọc từng chuỗi (mẫu, anten, subcarrier) theo thời gian ở tần số gốc, trước chuẩn
hoá, xử lý theo khối để không tràn RAM:

| Bộ lọc | Cách làm | Tham số (tự chọn, `config.PREPROCESS`) |
|---|---|---|
| Low-pass | Butterworth, `filtfilt` (không lệch pha) | bậc 4, cutoff 0.2 × Nyquist |
| Hamming | làm mượt bằng cửa sổ Hamming (trọng số chuẩn hoá) | cửa sổ 5 |
| Kalman | random walk 1D | R = var(sai phân)/2, Q = `q_ratio` · R, `q_ratio` = 1 |

`--filters none` (mặc định của SSHAR_ESP) hoặc tập con của `lowpass hamming kalman`. Với UT_HAR, mặc định
của `PREPROCESS` vẫn là cả ba bộ lọc, nên khi chạy UT-HAR "không lọc" phải truyền `--filters none`.

---

## 7. Dataset

### UT-HAR (định dạng SenseFi)

`UT_HAR/data/X_{train,val,test}.csv` (thực chất là NumPy binary, shape (N, 250, 90), xếp theo anten) và
`label/y_*.csv`. 3 anten × 30 subcarrier, T=250, 7 lớp. Split cố định của SenseFi.

### SSHAR ESP

- Cấu trúc: `<phòng>/esp/rx_{00,01,02}/subject_ZZ/amp_actAA_posBB_dirCC_repDD.npy`, mỗi file `(1, 56, 1000)`.
- **3 ESP32 receiver × 1 anten = 3 luồng** (3 nhánh MCS), 56 subcarrier, 1000 điểm = 5 s ở 200 Hz.
  Một mẫu = 3 file cùng tên ở 3 receiver → `(3, 1000, 56)` (anten, T, subcarrier).
- **`--data_path` là thư mục một phòng** (chứa `esp/`). Nếu đưa thư mục cha, `build_config` tự tìm thư mục
  con có `esp/rx_00` (với nhiều phòng sẽ lấy phòng đầu tiên theo tên). Không còn kiểm tra danh sách người
  (người dùng yêu cầu bỏ, họ bảo đảm dataset đúng).
- Local: `CodeForPaper/benchmark/data/sshar_amp_interp/room_02` (thư mục cha còn `room_01` với người
  01–10, **không** thuộc protocol). Kaggle: `/kaggle/input/datasets/phanvanhai/cmr-har-room2/room_02`.
- 10 người `01, 02, 03, 04, 09, 10, 11, 12, 13, 14` × 8 hành động × 80 bản ghi = 6400 mẫu.
- Cache mảng thô ra đĩa (`CSI_CACHE_DIR`, mặc định `/tmp/csi_cache` trên Kaggle), đọc song song
  (`CSI_LOAD_WORKERS` = 16). `SSHAR_SPLIT_VERSION = 'v5'` nằm trong khoá cache.

---

## 8. Protocol SSHAR ESP v5 (tóm tắt; chi tiết ở `docs/SSHAR_ESP_protocol_v5.md`)

- **Cross-user 5-fold theo cặp người, 6:2:2**: `SSHAR_USER_PAIRS = [(13,14), (2,10), (3,11), (1,9), (4,12)]`.
  Fold f: test = cặp f, val = cặp (f+1) mod 5, train = 6 người còn lại → 3840 / 1280 / 1280.
  `--user_case` = số fold.

  | Fold | Train | Val | Test |
  |---|---|---|---|
  | 0 | 01, 03, 04, 09, 11, 12 | 02, 10 | 13, 14 |
  | 1 | 01, 04, 09, 12, 13, 14 | 03, 11 | 02, 10 |
  | 2 | 02, 04, 10, 12, 13, 14 | 01, 09 | 03, 11 |
  | 3 | 02, 03, 10, 11, 13, 14 | 04, 12 | 01, 09 |
  | 4 | 01, 02, 03, 09, 10, 11 | 13, 14 | 04, 12 |

- **7 lớp**: `SSHAR_LABEL_MAP = {1:0, 2:1, 3:2, 4:3, 6:4, 7:5, 5:6, 8:6}`, tên
  `sit_down, stand_up, pick_up, fall, walk, run, static` (act05 nằm im + act08 phòng trống = `static`,
  gấp đôi các lớp khác). Không class weight.
- Batch 32, **100 epoch đủ (không dừng sớm)**, Adam lr 1e-3, **một seed 42**. Checkpoint = val acc 7 lớp cao
  nhất; hoà thì giữ **epoch sớm nhất**. Thống kê chuẩn hoá chỉ từ train của fold.
- **Thước đo**: chính = **accuracy 6 hành động** (chỉ mẫu có nhãn thật 0..5; đoán `static` là sai); phụ =
  accuracy 7 lớp, F1 macro 7 lớp. Báo mean ± std (ddof=1) qua 5 fold; so sánh mô hình bằng McNemar trên dự
  đoán gộp.
- **Tên run giống WiFormer**: `sshar_esp_user_c{fold}_{variant}`; variant = `amcs_tcn` + hậu tố khi lệch
  chuẩn (`_<bộ lọc nối bằng ->`, `_zscore`, `_zscore_rx`, `_nonorm`, `_tN`, `_eN`, `_bN`, `_lrX`, `_pN`, `_sN`).
- **Kết quả** (mỗi run một thư mục phẳng): `summary.txt`, `summary.csv`, `config.json`, `environment.json`,
  `best.pth`, `history.csv`, `curve.png`, `test/` (`predictions.csv` với cột
  `sample,true,pred,subject,file,correct,p_*`, `metrics.json`, confusion matrix...), `val/` (cùng file).
- Thứ tự mẫu test: người tăng dần, trong mỗi người tên file (`rx_00`) tăng dần, không xáo trộn (để McNemar
  ghép theo vị trí với WiFormer).
- Đã bỏ hoàn toàn cách chia theo lần lặp và 5 case cũ trên nhánh này.

### Chạy

```
# local / Kaggle, một fold
python -u run_all.py --dataset SSHAR_ESP --filters none --normalize minmax --user_case 0 \
    --data_path <thư mục phòng chứa esp/> --results_dir results --run_name sshar_esp_user_c0_amcs_tcn
# gộp 5 fold (+ McNemar nếu nhiều variant)
python summarize_folds.py --root results/v2 --variants amcs_tcn amcs_tcn_zscore amcs_tcn_zscore_rx [full]
```

Trên Kaggle: dán `kaggle.txt` vào một cell, chỉ sửa `DATA_PATHS`, `FOLDS`, `FILTERS`, `NORMALIZE`.
`DATA_PATHS` có thêm khoá `ut_har` chỉ để đồng bộ với các repo khác, cell không dùng.

---

## 9. Kết quả

### 9.1 UT-HAR (5 seed: 42, 3407, 1024, 2024, 0; minmax; patience 10)

| Cấu hình | Accuracy | F1 macro |
|---|---|---|
| Không lọc | **97.36 ± 0.34** | 95.88 ± 0.41 |
| Lọc đủ 3 bộ | 96.72 ± 0.52 | 95.21 ± 0.53 |
| Bài báo, AMCS+FC (Table 2, 1 lần) | 98.72 | 98.76 |
| Bài báo, AMCS-TCN GAP (Table 3) | 98.85 ± 0.12 | 98.68 ± 0.14 |

- Thấp hơn bài báo ~1.4 điểm acc, ~2.9 điểm F1. Nguyên nhân có thể: bài báo chia ngẫu nhiên 80/20 (dễ hơn
  split SenseFi), không rõ dataset, P/R/F1 có thể tính weighted; tham số lọc không biết.
- Lọc làm kém đi (p ≈ 0.05) → mặc định không lọc. Chưa chạy `zscore_sample` hay `none` trên UT-HAR (std
  thô ~5.9 nên `none` làm jitter vô tác dụng).

### 9.2 SSHAR ESP, protocol v5 (`results/v2/`, 5 fold, seed 42, không lọc)

| Fold | Test | minmax acc6 | zscore acc6 | minmax acc7 | zscore acc7 | minmax F1 | zscore F1 |
|---|---|---|---|---|---|---|---|
| 0 | 13, 14 | 45.94 | 68.33 | 44.92 | 75.94 | 45.00 | 72.64 |
| 1 | 02, 10 | 52.50 | 72.08 | 64.30 | 78.83 | 56.56 | 75.53 |
| 2 | 03, 11 | 50.10 | 72.19 | 55.55 | 78.98 | 51.21 | 76.14 |
| 3 | 01, 09 | 60.94 | 71.56 | 66.56 | 78.67 | 64.24 | 75.20 |
| 4 | 04, 12 | 53.85 | 67.19 | 60.70 | 75.08 | 58.67 | 71.12 |
| **Mean ± std** | | **52.67 ± 5.52** | **70.27 ± 2.34** | 58.41 ± 8.61 | **77.50 ± 1.85** | 55.13 ± 7.34 | **74.12 ± 2.15** |

- McNemar (4800 mẫu hành động gộp): b = 694 (chỉ minmax đúng), c = 1539 (chỉ zscore đúng), **p ≈ 4e-73**;
  7 lớp p ≈ 4e-130. zscore thắng ở mọi fold.
- Best epoch / val acc6 / test acc6:
  - minmax: (43, 76.9, 45.9), (72, 50.7, 52.5), (25, 68.4, 50.1), (38, 61.3, 60.9), (28, 30.0, 53.9)
  - zscore: (94, 77.7, 68.3), (92, 76.2, 72.1), (89, 73.3, 72.2), (48, 66.9, 71.6), (33, 67.5, 67.2)
- Acc6 theo người (minmax → zscore): 01 68.5→77.5, 02 65.4→85.0, 03 70.6→72.7, 04 36.0→62.5,
  09 53.3→65.6, 10 39.6→59.2, 11 29.6→71.7, 12 71.7→71.9, 13 62.1→74.2, 14 29.8→62.5.
- Recall theo lớp (minmax → zscore): sit 57.4→59.2, stand 50.2→59.0, pick 57.2→78.2, fall 56.2→79.5,
  walk 68.1→80.6, run 26.8→65.0, static 75.6→99.2.
- Nhầm lẫn lớn nhất (cộng 5 fold):
  - minmax: run→walk 381, walk→run 168, fall→sit 168, static→pick 151, stand→sit 148.
  - zscore: run→walk 259, stand↔sit 155 mỗi chiều, walk→run 153, fall→sit 152.
- Mỗi fold ~6300 s trên T4.

### 9.3 Kết quả SSHAR cũ (nhánh `sshar_esp`, không so được với v5)

8 lớp, 7:1:2. Chia theo lần lặp p10: 97.34 (dễ, cùng người ở mọi tập). Cross-user case 0 (train 7 người,
val 12, test 13, 14) p20: test 42.58 / val 76.09; người 13 59.2%, người 14 25.9%; act08 đúng 0% (cả 160
mẫu bị đoán thành act07). Có lọc: 40.86. Chẩn đoán lúc đó: lối tắt mức biên độ (biên độ của người 13, 14 thấp
hơn ~0.5–0.7), hai nhóm người A (01, 02, 03, 10, 11, 12) và B (04, 09, 13, 14) khác nhau theo receiver → là
lý do thêm `zscore_sample`.

---

## 10. Nhận xét chính

1. **Mức biên độ tuyệt đối là lối tắt không khái quát sang người mới.** Với minmax, lỗi có dạng "cả một lớp
   của một người bị gán sang lớp khác" (vd. static→pick_up, run→pick_up ở fold 1, fall→sit_down trên val
   fold 1). zscore xoá mức biên độ từng mẫu và sửa phần lớn các lỗi này; người yếu được nâng nhiều nhất
   (khoảng cách tốt nhất–kém nhất từ 42 xuống 26 điểm).
2. **Với minmax, val không dự báo được test** (fold 0: 76.9 vs 45.9; fold 4: 30.0 vs 53.9), val loss thấp
   nhất từ epoch 7–15, train acc 92–98% → overfit theo người. Với zscore, val–test sát nhau (0–9 điểm) và best
   epoch muộn hơn.
3. **Lỗi còn lại là giữa các cặp chuyển động giống nhau**: run/walk, sit_down/stand_up, fall→sit_down.
4. **Lọc không có lợi** trên UT-HAR; chưa đánh giá trên v5.
5. Độ lệch chuẩn hiện là giữa các fold, một seed; chưa đo dao động do seed.

## 11. Lưu ý khi viết báo cáo

- Lọc và chuẩn hoá đều **không có trong code gốc**; tham số lọc tự chọn. Phải ghi rõ.
- `zscore_sample` được chọn sau khi đã thấy kết quả test → báo **cả hai dòng**: `minmax` (tái lập gần bài
  gốc) và `zscore` (z-score theo từng mẫu, gần với WiFormer). Dòng "cùng chuẩn hoá với WiFormer" phải là
  `zscore_rx` (chưa chạy, khoảng 9 giờ cho 5 fold).
- Batch 32 (bài báo 64), split SenseFi (bài báo ngẫu nhiên 80/20), F1 macro (bài báo có thể weighted).

---

## 12. Việc còn mở / bước tiếp theo đề xuất

1. So với WiFormer v5: đặt kết quả WiFormer (thư mục `sshar_esp_user_c{fold}_full`) cùng gốc với
   `results/v2` rồi `python summarize_folds.py --root <gốc chung> --variants amcs_tcn amcs_tcn_zscore amcs_tcn_zscore_rx full`
   (`amcs_tcn_zscore_rx` là variant so sánh công bằng với WiFormer: cùng chuẩn hoá).
2. (Tuỳ chọn) Ablation lọc trên v5: `FILTERS = "lowpass hamming kalman"`, `NORMALIZE = "zscore_rx"` →
   variant `amcs_tcn_lowpass-hamming-kalman_zscore_rx` (cùng nền chuẩn hoá với WiFormer); ~9 giờ cho 5 fold.
3. (Tuỳ chọn) UT-HAR với `--normalize none` và `zscore_sample` (5 seed) để có bảng chuẩn hoá đầy đủ.
4. (Tuỳ chọn) Nhiều seed trên SSHAR: mỗi seed là một run riêng (`--seeds 3407` → hậu tố `_s3407`).
5. `kaggle.txt` ghi `DATA_PATHS['sshar_esp']` không có `/room_02` ở cuối; người dùng đang dùng đường dẫn có
   `/room_02`. Cả hai đều chạy (tự tìm `esp/`). Chưa đổi vì người dùng chưa xác nhận "làm đi".
