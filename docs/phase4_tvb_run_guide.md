# Giai đoạn 4 · Phần `TVB`: trạng thái và cách chạy

Đi kèm [bản phân công](phase4_delegation_tva_tvb.md) và [báo cáo của `TVA`](phase4a_tva_execution_report.md). Toàn bộ mã của `TVB` chạy **thuần CPU**. Không còn bước nào cần chạy thêm GPU.

## 1. Trạng thái

Toàn bộ sản phẩm của `TVB` đã chạy trên dữ liệu thật: Bảng 1, 2, 3, kiểm định `val`/`test`, 6 hình 300 DPI và notebook Phần B.

## 2. Dữ liệu cần để vẽ lại Hình 1, 4, 5 trên máy khác

Không cần tải cả `full_volume_v1.zip` (~83 GB). Zip trên Drive cho phép đọc từng đoạn, nên có thể lấy riêng từng file (khoảng 1 GB tổng cộng).

| Zip trên Drive | File cần lấy |
| :--- | :--- |
| `full_volume_v1.zip` | `.npz` của `ISPY2_564234`, `ISPY2_824512` (Hình 1); `NACT_39`, `DUKE_780`, `ISPY2_573919`, `DUKE_789` (Hình 4); `DUKE_114`, `ISPY2_934906` (Hình 5) |
| `M2_IP3_val_probs.zip` | `DUKE_114_prob.nii.gz`, `ISPY2_934906_prob.nii.gz` |
| `phase4a_masks_all.zip` | Với 4 ca Hình 4: mask của `M1_IP3/test`, `M2_IP3/test`, `M2_IP3/test_postprocessed` |

Đường dẫn bên trong zip trùng với đường dẫn trong repo, giải nén thẳng vào thư mục gốc.

## 3. Lệnh chạy (PowerShell, từ thư mục gốc repo)

```powershell
python -m pip install -r requirements.txt
```

```powershell
python scripts/run_statistical_analysis.py --split val
```

```powershell
python scripts/run_statistical_analysis.py --split test
```

```powershell
python scripts/generate_figures.py
```

Hình thiếu dữ liệu được in `[SKIP]` kèm đúng tên file. Kết quả nằm ở `outputs/analysis/` và `outputs/figures/`.

## 4. Lưu ý về log huấn luyện cho Hình 3

Git chỉ theo dõi log của `M1_IP3`, `M2_IP3`, `M3_IP3`. Hình 3 còn cần `history.csv` của `M1_IP1`, `M1_IP2` và `run_summary.json` của `M1_IP1`, `M1_IP2`, `D0_context_control/M1_IP3`, 7 biến thể `M1_IP3_*`. Tải từ `outputs/baseline/` trên Drive và đặt vào đúng thư mục cùng tên.

## 5. Quy tắc đã cài trong mã (nên ghi vào báo cáo)

- **Hình 4** (trên `test`, theo `M2 + PP`): u lớn một ổ, u nhỏ và u đa ổ lấy ca có Dice gần trung vị nhóm nhất; ca thất bại là Dice thấp nhất.
- **Hình 1, 5** (trên `val`): xem `select_input_cases` và `select_postprocessing_cases` trong `scripts/generate_figures.py`. Có thể tự chỉ định bằng `--fig1-cases`, `--fig4-cases`, `--fig5-cases`.
- **Hình 5** dùng `src/postprocessing` của `TVA` với tham số đã khóa trong `postprocessing_config.json`; PP2 dùng cùng ngưỡng.
- HD95 chỉ tính trên các ca hữu hạn. p-value chưa hiệu chỉnh đa so sánh, phần phân nhóm chỉ nên đọc theo hướng thăm dò.

## 6. Điểm cần nêu trong phần Thảo luận

`PP3` làm giảm mạnh HD95 và dương tính giả, nhưng số ca test mất hẳn khối u (`Dice = 0`) tăng: `M1` từ 2 lên 30, `M2` từ 5 lên 27, `M3` từ 3 lên 42 (trên 300 ca). Phần lớn là u nhỏ (≤ Q25). Với `M2`, mean Dice nhóm u nhỏ gần như không đổi (0,5577 → 0,5606, CI chứa 0).

## 7. Lưu ý về Hình 5

- Dòng đa ổ dùng `ISPY2_934906`, được chọn để **minh họa cơ chế** của PP3, không phải ca điển hình. Trong 65 ca đa ổ của `val`, chỉ 2 ca PP3 giữ được từ hai cụm trở lên cùng trúng khối u (`DUKE_114` và ca này). Ở ca này `PP2` làm `Dice` giảm từ 0,940 xuống 0,748, `PP3` giữ 0,942.
- Chú thích hình trong báo cáo nên ghi rõ điều trên. Trong 15 ca đa ổ mà PP3 giữ lại từ hai cụm, 13 ca không có đủ hai cụm trúng khối u.
