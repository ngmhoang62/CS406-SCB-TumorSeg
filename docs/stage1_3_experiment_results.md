# Kết Quả Thực Nghiệm Giai Đoạn 1–3b (`full_volume_v1` CLI Pipeline)

Tài liệu này lưu lại toàn bộ kết quả định lượng và đánh giá trung thực của **13 runs đã hoàn tất** trong Giai đoạn 1, 2, 3 và 3b trên Google Colab Pro (đủ toàn bộ Giai đoạn 1, 2, 3 và 3b), đối chiếu trực tiếp từ `run_summary.json`, `history.csv`, `resource_profile.json`, `selected_input.json` và output của `notebooks/FullVolume_Pipeline_Experiments.ipynb` trên Google Drive (`CS406-IPA/outputs/baseline/`).

---

## 1. Thiết lập dữ liệu & Giao thức chung

- **Dữ liệu:** MAMA-MIA DCE-MRI toàn trường nhìn (`full_volume_v1`, 1 mm đẳng hướng hướng RAS, z-score chung các pha).
  - Tổng số ca hợp lệ: **1.480 ca** (`1.003` train / `177` val / `300` test).
  - `data_signature`: `bf527c58de9a909a602683caef4df9ca961442f07c09d33d8a1745287f0eb4a5`
- **Phần cứng chạy thực tế:** Google Colab Pro — **NVIDIA L4** (`22.03 GB` VRAM, hỗ trợ `bf16`), `53.0 GB` System RAM, `12` CPU cores, chi phí **`2.33 compute units/giờ`** ở Giai đoạn 1–3, tăng lên **`2.73 compute units/giờ`** ở Giai đoạn 3b (5 nhánh cải tiến mới).
- **Siêu tham số huấn luyện & validation đồng nhất:**
  - `patch_size`: `[96, 96, 96]`, `positive_patch_probability = 0.5`, `patches_per_case = 1`.
  - **Effective batch size = 8** trên mọi mô hình (`batch=8` cho M1/M2/`dual-add`/`boundary`; `batch=4, grad_accum=2` cho `M3` và `dual-gated` do cả hai dùng `InstanceNorm3d`/`LayerNorm` nên tương đương toán học).
  - Optimizer: `AdamW (fused=True, lr=3e-4, weight_decay=1e-5)`, `LinearWarmupCosineAnnealingLR` (`warmup=5`, `max_epochs=120`), AMP `bfloat16`.
  - Validation: full-volume sliding window Gaussian mỗi **5 epochs** (`val_interval=5`, `sw_overlap=0.25`, `threshold=0.5`).
  - Early Stopping: `patience=25`, `min_epochs=40`.
  - Checkpoint lưu mỗi 5 epochs (`save_last_every=5`); `best.pt` chọn theo **full-volume validation Dice**.

---

## 2. Giai đoạn 1 — So sánh cấu hình đầu vào trên `M1` (`PlainConvUNet` 6 tầng, 31.2M params)

| Run | Đầu vào | Best Val Dice | Best Epoch | Best Val Loss | Last Epoch | Train Loss (cuối) | Train Dice (max / cuối) | Thời gian | Trạng thái |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `M1_IP1` | `Z(Post1)` (1 kênh) | `0.5907` (`0.59066`) | 120 | `0.4503` | 120/120 | `0.3797` | `0.6777 / 0.6569` | ~3g 50p | Hoàn tất |
| `M1_IP2` | `Z(Post1) − Z(Pre)` (1 kênh) | `0.6763` (`0.67632`) | 65 | `0.3549` | 90/120 | `0.3605` | `0.6882 / 0.6855` | ~2g 52p | Early Stop |
| **`M1_IP3`** | **`[Post1, Post1 − Pre]` (2 kênh)** | **`0.7003`** (`0.70035`) | **100** | **`0.3235`** | **120/120** | **`0.3471`** | **`0.7078 / 0.6976`** | **6g 00p** (`359.8m`) | **Được `select-input` chọn** |

**Nhận xét Giai đoạn 1:**
- Thứ hạng tăng đơn điệu đúng kỳ vọng vật lý DCE-MRI: `IP1 (0.5907)` → `IP2 (0.6763, +8.56%)` → `IP3 (0.7003, +10.97% vs IP1, +2.40% vs IP2)`.
- Đỉnh `val_dice = 0.7003` ở Ep 100 trùng với `val_loss` thấp nhất (`0.3235`) và khớp sát `train_dice` (~0.70).

---

## 3. Giai đoạn 2 — So sánh 3 Backbone trên đầu vào đã chọn (`IP3`)

| Backbone | Run | Kiến trúc | Params | Effective Batch / SW Batch | Best Val Dice | Best Epoch | Best Val Loss | Last Epoch | Thời gian | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `M1` | `M1_IP3` | PlainConvUNet (6 tầng) | 31.2M | `8` (`8x1`) / `16` | `0.7003` | 100 | `0.3235` | 120/120 | 6g 00p | Mốc đối chứng Stage 1 |
| **`M2`** | **`M2_IP3`** | **AttentionUNet3D (5 tầng)** | **16.7M** | **`8` (`8x1`) / `16`** | **`0.7152`** (`0.71517`) | **90** | **`0.3078`** | **115/120** | **~4g 47p** *(2 lượt)* | **Quán quân (+1.49% vs M1, nhẹ 1/2)** |
| `M3` | `M3_IP3` | SwinUNETR3D (`feat=48`) | 62.2M | `8` (`4x1`, accum=2) / `4` | `0.6730` (`0.67300`) | 50 | `0.3565` | 75/120 | 9g 57p (`597.2m`) | Early Stop sớm, bão hòa ở 0.673 |

**Nhận xét Giai đoạn 2:**
- `M2` (`AttentionUNet3D`) vượt `M1` tới **`+1.49%`** ở đỉnh (`0.7152` vs `0.7003`) và giữ ổn định 5 mốc val cuối ở `0.694 – 0.705` (TB `0.699`), dù chỉ có một nửa số tham số so với `M1`.
- `M3` (`SwinUNETR3D`, 62.2M) khởi đầu nhanh (`0.5869@ep10`) nhưng chững lại từ Ep 50 khi huấn luyện từ đầu trên 1.003 ca đa trung tâm.

---

## 4. Giai đoạn 3 — So sánh các biến thể cải tiến trên `M1 + IP3`

| Run | Mô tả biến thể | Params | Effective Batch / SW Batch | Best Val Dice | Chênh vs `M1_IP3` | Best Ep | Val Loss (@ best) | Last Ep | TB `val_dice` 3 mốc cuối (Ep 110, 115, 120) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M2_IP3` *(tham chiếu)* | AttentionUNet3D baseline | 16.7M | `8` / `16` | `0.7152` | `+1.49%` | 90 | `0.3078` | 115/120 | — *(ES ở Ep 115)* |
| **`M1_IP3`** *(đối chứng)* | 1 encoder concat | 31.2M | `8` / `16` | **`0.7003`** | `0.00%` | 100 | **`0.3235`** | 120/120 | `0.6770` (`0.6758 / 0.6787 / 0.6766`) |
| `M1_IP3_dual-add` | 2 encoder cộng feature maps | 45.2M | `8` / `16` | `0.6966` (`0.69660`) | **`-0.37%`** | 110 | `0.3284` | 120/120 | **`0.6930`** (`0.6966 / 0.6926 / 0.6898`) |
| `M1_IP3_boundary` (`w=0.2, r=1`) | Đầu phụ học dải biên lúc train | 31.2M | `8` / `16` | `0.6899` (`0.68993`) | **`-1.04%`** | 120 | `0.3361` | 120/120 | `0.6893` (`0.6882 / 0.6897 / 0.6899`) |
| `M1_IP3_dual-gated` | 2 encoder + cổng không gian theo voxel | 45.2M | `8` (`4x1`, accum=2) / `8` | `0.6730` (`0.67299`) | **`-2.73%`** | 95 | `0.3529` | 120/120 | `0.6640` (`0.6634 / 0.6632 / 0.6655`) |

**Đánh giá trung thực Giai đoạn 3:**
- **Cả 3 biến thể đều không vượt được đỉnh `val_dice` của `M1_IP3` baseline (`0.7003`)**, đồng thời thấp hơn rõ rệt so với `M2_IP3` (`0.7152`).
- **`dual-gated` đạt kết quả tệ nhất (`-2.73%`)**: nặng thêm 14M tham số nhưng hiệu năng chỉ ngang `M3_IP3` (`0.6730`), thấp hơn nhiều so với ghép kênh ngay đầu vào (`concat`) hay cộng thẳng (`dual-add`).
- **`dual-add` (`-0.37%`) và `boundary` (`-1.04%`) tuy thua nhẹ ở đỉnh nhưng giữ pha cuối (Ep 110–120) ổn định hơn `M1_IP3` baseline**: trong khi `M1_IP3` giảm nhẹ về TB `0.6770` ở 3 mốc cuối, `dual-add` giữ TB `0.6930` và `boundary` tăng đều tới Ep 120 (`0.6899`). Ngoài ra, biến thể `boundary` mới chỉ quan sát qua `val_dice`, chưa chấm `HD95`.

---

## 5. Giai đoạn 3b — 5 nhánh cải tiến mới (`C1`, `E1`, `E2`, `D0`, `D1`) trên `M1 + IP3`

*(Tổng hợp lúc `13:16 GMT+7` ngày `09-12-2026` từ `run_summary.json`, `history.csv`, `resource_profile.json` trên Google Drive cho đủ **5/5 nhánh đã hoàn tất**)*

| Nhánh | Run | Mode / Đặc điểm | Params | Best Val Dice | Chênh vs `M1_IP3` | Best Ep | Val Loss (@ best) | Last Ep | TB `val_dice` 3 mốc cuối | Peak VRAM / RAM | Thời gian |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M2_IP3` *(tham chiếu)* | `M2_IP3` | AttentionUNet3D baseline (`patch_after_crop`) | 16.7M | `0.7152` | `+1.49%` | 90 | `0.3078` | 115/120 | — *(ES ở Ep 115)* | — | ~4g 47p |
| `M1_IP3` *(đối chứng gốc)* | `M1_IP3` | PlainConvUNet (`patch_after_crop`) | 31.2M | `0.7003` | `0.00%` | 100 | `0.3235` | 120/120 | `0.6770` (`0.6758 / 0.6787 / 0.6766`) | — | 6g 00p |
| **`D0`** *(đối chứng mode mới)* | `D0_context_control/M1_IP3` | PlainConvUNet (`case_before_crop`) | 31.2M | **`0.7045`** (`0.70448`) | **`+0.41%`** | 95 | **`0.3263`** | 120/120 | **`0.6947`** (`0.6959 / 0.6940 / 0.6942`) | `10.21 GB` / `36.80 GB` | ~5g 12p |
| `C1` | `M1_IP3_cse` | Channel/Spatial Squeeze-Excite (`patch_after_crop`) | 31.2M | `0.6975` (`0.69749`) | **`-0.29%`** | 75 | `0.3267` | 100/120 *(ES)* | `0.6566` (`0.6439 / 0.6378 / 0.6882`) | `10.02 GB` / `42.42 GB` | ~4g 07p |
| `E1` | `M1_IP3_meta-concat` | Ghép metadata thời gian ở bottleneck (`patch_after_crop`) | 31.2M | `0.6909` (`0.69094`) | **`-0.94%`** | 70 | `0.3415` | 95/120 *(ES)* | `0.6460` (`0.6369 / 0.6498 / 0.6513`) | `10.02 GB` / `41.53 GB` | ~4g 33p |
| `E2` | `M1_IP3_meta-film` | Điều biến FiLM theo thời gian (`patch_after_crop`) | 31.2M | `0.6476` (`0.64764`) | **`-5.27%`** | 50 | `0.3828` | 75/120 *(ES)* | `0.6278` (`0.6390 / 0.6022 / 0.6420`) | `10.02 GB` / `41.51 GB` | ~3g 29p |
| `D1` | `M1_IP3_global-context` | Global context 3D (`case_before_crop`) | 31.3M | `0.6298` (`0.62981`) | **`-7.05%`** *(vs `D0`: **`-7.47%`**)* | 30 | `0.4206` | 55/120 *(ES)* | `0.6022` (`0.6002 / 0.5877 / 0.6186`) | `13.16 GB` / `36.90 GB` | ~3g 40p |

**Đánh giá trung thực Giai đoạn 3b (5/5 runs đã hoàn tất):**
- **Cả 4 nhánh cải tiến thực sự ở Stage 3b (`C1: cse`, `E1: meta-concat`, `E2: meta-film`, `D1: global-context`) đều thua `M1_IP3` (`0.7003`)** và đều bị Early Stopping dừng sớm trong khoảng Ep 55–100.
- **`D1` (`global-context`) đạt kết quả tệ nhất toàn bộ dự án (`0.6298` @ Ep 30, Early Stop ở Ep 55)**: tụt **`-7.47%`** so với đối chứng cùng chế độ `D0` (`0.7045`) và **`-7.05%`** so với `M1_IP3` gốc (`0.7003`), trong khi lại tiêu tốn VRAM cao nhất nhóm Stage 3b (`13.16 GB`) và chạy chậm nhất (`1.53 s/step`).
- **`E2` (`meta-film`) đứng áp chót (`0.6476`, `-5.27%`)**, tiếp theo là `E1` (`meta-concat`, `0.6909`, `-0.94%`) và `C1` (`cse`, `0.6975`, `-0.29%`).
- **`D0` (`D0_context_control/M1_IP3`, `0.7045`, `+0.41%`)** là run duy nhất ở Stage 3 + 3b vượt `M1_IP3` gốc, chứng tỏ hiệu quả đến từ chế độ augmentation `case_before_crop` (giữ `TB 3 mốc cuối = 0.6947`), hoàn toàn không phải từ nhánh `global-context`.
- **Tổng kết toàn bộ 13 runs (Stage 1–3b):** Cả **7/7 biến thể cải tiến trên `M1 + IP3`** (`dual-add`, `boundary`, `dual-gated`, `cse`, `meta-concat`, `meta-film`, `global-context`) đều **không vượt được** `M1_IP3` baseline (`0.7003`), và **`M2_IP3` (`AttentionUNet3D`, `16.7M`, `best_val_dice = 0.7152`)** vẫn giữ vững vị trí số 1 toàn dự án (`+1.49%` so với `M1_IP3`, `+1.07%` so với `D0`).

---

## 6. Nhật ký Checkpoint trên Google Drive & Compute Units

Thư mục kết quả & checkpoint trên Google Drive: **[CS406-IPA/outputs/baseline (13 runs)](https://drive.google.com/drive/folders/1jXth04B02v67v7OBkjJ6z0TtqGPSv59e)**.

### Danh sách 13 checkpoint `best.pt` đã ghi nhận trên `CS406-IPA/outputs/baseline/`
*(8 run Stage 1–3 xác nhận qua Cell 9 lúc `30-11-2026 14:57:33 GMT+7`; 5 run Stage 3b kiểm tra trực tiếp trên Drive lúc `09-12-2026 13:16 GMT+7`)*

| Thư mục run | Kích thước `best.pt` | Thời điểm sửa lần cuối (GMT+7) |
| :--- | :---: | :---: |
| `M1_IP1/best.pt` | `357.14 MB` | `27-11-2026 01:57:03` |
| `M1_IP2/best.pt` | `357.14 MB` | `27-11-2026 04:06:05` |
| `M1_IP3/best.pt` | `357.15 MB` | `28-11-2026 02:11:40` |
| `M2_IP3/best.pt` | `190.81 MB` | `29-11-2026 00:30:41` |
| `M3_IP3/best.pt` | `719.03 MB` | `29-11-2026 08:44:46` |
| `M1_IP3_dual-add/best.pt` | `517.70 MB` | `29-11-2026 21:07:36` |
| `M1_IP3_dual-gated/best.pt` | `517.77 MB` | `30-11-2026 03:06:08` |
| `M1_IP3_boundary/best.pt` | `357.15 MB` | `30-11-2026 14:57:07` |
| `M1_IP3_cse/best.pt` | `357.18 MB` | `08-12-2026 03:43:56` |
| `M1_IP3_meta-concat/best.pt` | `357.34 MB` | `08-12-2026 08:10:13` |
| `M1_IP3_meta-film/best.pt` | `357.34 MB` | `08-12-2026 11:45:24` |
| `D0_context_control/M1_IP3/best.pt` | `357.15 MB` | `08-12-2026 21:23:14` |
| `M1_IP3_global-context/best.pt` | `358.34 MB` | `09-12-2026 00:53:42` |

- **Compute Units (Colab Pro — NVIDIA L4):**
  - Giá GPU L4: `2.33 compute units/giờ` (Stage 1–3) → **`2.73 compute units/giờ`** (Stage 3b — 5 nhánh cải tiến mới).
  - Số dư theo mốc: `347.68` (ban đầu) → `275.61` (hết Stage 2) → `220.24` (bắt đầu Stage 3b ngày `08-12-2026 00:52 GMT+7`) → **`156.93 units`** (hiện tại sau khi xong đủ 13/13 runs ngày `09-12-2026`; tổng tiêu thụ **`190.75 units`**).
- **Đánh giá trên `val`/`test` (`evaluate`):** Chưa chạy bất kỳ lệnh `evaluate --split test` hay `evaluate --split val` nào (Cell 8 chưa thực thi).
