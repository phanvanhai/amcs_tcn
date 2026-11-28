# Ghi chú: các chế độ chuẩn hoá và so sánh với WiFormer v5

Cập nhật 2026-11-28.

## Vấn đề

`zscore_sample` từng được mô tả là "giống hệt WiFormer" (trong code, `config.py` và `docs/AMCS_TCN_report.md`). Mô tả này **không đúng**. Hai cách giống nhau ở bước trừ trung bình, nhưng khác nhau ở bước chia độ lệch chuẩn.

Trên SSHAR ESP, mỗi RX chỉ có 1 anten, nên "luồng" (stream) = RX = anten.

| Chế độ | Trừ trung bình | Chia độ lệch chuẩn | Số std / mẫu (SSHAR) |
|---|---|---|---|
| `zscore_sample` | theo (luồng, subcarrier), trên trục thời gian | **mỗi (luồng, subcarrier) một std**, trên trục thời gian | 3 × 56 = 168 |
| `zscore_rx` (mới) = **WiFormer v5** | theo (luồng, subcarrier), trên trục thời gian | **một std cho mỗi (mẫu, luồng)**, tính trên mọi subcarrier và thời gian | 3 |

Cả hai chế độ:
- dùng std không lệch (ddof = 1) và cộng `1e-6` vào mẫu số;
- không dùng thống kê của tập dữ liệu;
- bỏ mức biên độ tuyệt đối.

**Khác biệt về ý nghĩa:**
- `zscore_sample` đưa **mọi subcarrier về cùng thang đo**. Một subcarrier gần như chỉ có nhiễu bị khuếch đại ngang với subcarrier nhạy nhất.
- `zscore_rx` chia cả 56 subcarrier của một RX cho cùng một số, nên **giữ được độ mạnh tương đối giữa các subcarrier**. Subcarrier dao động mạnh vẫn mạnh hơn, tức mô hình vẫn biết kênh nào nhạy với chuyển động.

Code tương ứng trong WiFormer v5 (`models/wiformer_v5.py`, `WiFormerV5.preprocess`, x có shape (B, R, S, T)):

```python
x = x - x.mean(dim=-1, keepdim=True)                              # mean theo (rx, sub)
std = x.flatten(2).std(dim=-1).view(B, self.n_rx, 1, 1) + 1e-6    # 1 std / (mẫu, rx)
x = x / std
```

`zscore_per_rx` trong `datasets/csi_dataset.py` làm đúng phép tính này trên x có shape (N, A, T, S). Đã kiểm tra bằng số trên dữ liệu ngẫu nhiên: sai khác tối đa so với hàm `preprocess` của WiFormer là ở mức sai số float32.

## Thay đổi

- Thêm chế độ **`--normalize zscore_rx`** (Kaggle: `NORMALIZE = "zscore_rx"`). Tên run có hậu tố `_zscore_rx`, ví dụ `sshar_esp_user_c0_amcs_tcn_zscore_rx`.
- **Giữ nguyên `zscore_sample`**, để 5 run `amcs_tcn_zscore` đã có (`results/v2/`) vẫn tái lập được. Chỉ sửa phần mô tả.

## Hệ quả cho báo cáo

- Kết quả `amcs_tcn_zscore` (70.27 ± 2.34 % accuracy 6 hành động) dùng **z-score theo từng subcarrier**, chưa phải chuẩn hoá của WiFormer. Ghi rõ là "z-score theo từng mẫu, gần với WiFormer".
- Để so sánh "cùng chuẩn hoá, chỉ khác kiến trúc", cần chạy 5 fold với `NORMALIZE = "zscore_rx"`, khoảng 9 giờ trên T4, rồi chạy:
  ```
  python summarize_folds.py --root <gốc chung> --variants amcs_tcn amcs_tcn_zscore amcs_tcn_zscore_rx full
  ```
- Thứ tự báo cáo đề xuất:
  1. `minmax`: gần cách làm phổ biến, như SenseFi;
  2. `zscore_rx`: cùng chuẩn hoá với WiFormer, là so sánh kiến trúc công bằng nhất;
  3. `zscore_sample` (tuỳ chọn): biến thể z-score theo từng subcarrier.

  Cả ba lựa chọn chuẩn hoá đều không có trong code gốc của tác giả.
