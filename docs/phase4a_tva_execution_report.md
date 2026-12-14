# Báo cáo thực thi Phase 4A (`TVA`): Kiểm toán mã nguồn, Hậu xử lý 3D và Đánh giá thực nghiệm (`Val` & `Test`)

Tài liệu ghi lại toàn bộ quá trình tiếp nhận nhánh `TVA_phase_4` (PR #5, merge vào `main` tại commit **`2586272`**), kiểm toán — vá lỗi — tối ưu phần cứng, thực nghiệm chạy thật trên GPU local **NVIDIA RTX 4050 Laptop 6 GB**, bảng kết quả định lượng đầy đủ trên tập `Validation` (`177` ca) và tập `Test` khóa (`300` ca), cùng vị trí lưu trữ toàn bộ tệp đầu ra trên **GitHub** và **Google Drive**.

> **Phạm vi tài liệu:** Chỉ tổng hợp và báo cáo trọn vẹn phần việc của **`TVA`**. Không can thiệp vào mã nguồn phần việc của **`TVB`** (phân tích thống kê Bootstrap/Wilcoxon và trực quan hóa 6 nhóm hình).

---

## 1. Bối cảnh tiếp nhận & Môi trường thực thi

- **Bối cảnh:** Do thành viên nhóm không có GPU local để tự chạy đánh giá full-volume trên 177 ca `val` và 300 ca `test`, nhánh `TVA_phase_4` (`4d6c8f6`) đã được merge vào `main` tại **`2586272`**, sau đó tiến hành kiểm toán kỹ thuật và chạy thực nghiệm hoàn chỉnh trên máy local của trưởng nhóm.
- **Môi trường thực thi thực tế (0 Colab compute units):**
  - Hệ điều hành & runtime: Windows (PowerShell 5.1), Python `3.12.10` (`venv/`), PyTorch `2.14.1+cu126` (bảo toàn nguyên bản cùng bản vá SimpleITK Unicode `_simpleitk_unicode_fix.py`).
  - Phần cứng GPU/CPU: `NVIDIA GeForce RTX 4050 Laptop GPU` (`5.997 GiB` VRAM khả dụng, hỗ trợ `bfloat16: True`). Bổ sung `seaborn 0.13.2` vào `venv/`.
  - Đầu vào đã kiểm tra đủ 100%: `outputs/baseline/selected_input.json` (`IP3`), 3 bộ checkpoint `M1_IP3`, `M2_IP3`, `M3_IP3` (`best.pt`, `run_summary.json`, `history.csv`, `resource_profile.json`) và `data/processed/full_volume_v1/` (`1.480/1.480` tệp `.npz` + `manifest.json`).

---

## 2. Kiểm toán, Vá lỗi & Tối ưu hóa hậu tiếp nhận

Trong quá trình chạy kiểm thử thực tế trên dữ liệu MAMA-MIA, mã nguồn TVA ban đầu phát sinh 5 vấn đề về tương thích hệ điều hành, hướng quét MRI lâm sàng, tốc độ CPU và logic chọn ngưỡng hậu xử lý. Các bản vá đã được áp dụng và khóa kiểm thử hồi quy:

1. **Cho phép độ nghiêng gantry nhẹ trong hệ RAS (`scripts/run_postprocessing.py` — `is_ras_direction`):**
   - *Vấn đề:* Lệnh kiểm tra cũ `np.allclose(..., np.diag([-1, -1, 1]))` bị crash ngay ở ca đầu tiên `DUKE_001` do ma trận hướng có độ nghiêng ~2.1° (`-0.999, -1.0, 0.999`, lệch `-0.037`).
   - *Khắc phục:* Thay bằng `is_ras_direction(direction)` kiểm tra chiếu trục chính `np.diag(mat) * [-1.0, -1.0, 1.0] > 0.9`.
2. **Tối ưu tốc độ HD95 & `PP3` bằng `cKDTree` và cache GT (`src/evaluation/metrics.py`, `src/postprocessing/pipeline.py`, `scripts/run_postprocessing.py`):**
   - *Vấn đề:* `distance_transform_edt` trên toàn thể tích 3D bị lặp lại 18 lần/ca trong `tune-val`, gây chậm nghiêm trọng trên CPU.
   - *Khắc phục:* Thay bằng trích xuất bề mặt 6-lân cận + `scipy.spatial.cKDTree` (`prepare_truth_surface_cache`, `_component_surface_points`) và `prepare_truth_cache` tính 1 lần cho mỗi ca. Độ sai lệch hình học so với EDT toàn thể tích `< 1e-6 mm`; thời gian đo thực tế trên `DUKE_001` cho trọn chu trình `prepare_truth_cache + PP0 + PP2 + PP3 + score` còn **`2.83s`/ca**.
3. **Lọc "hạt bụi tái mẫu" GT và hiệu chỉnh quy tắc chọn `PP_selected` (`scripts/run_postprocessing.py` — `prepare_truth_cache`, `select_candidate`, `--from-ablation`):**
   - *Phát hiện thực nghiệm:* Trên 177 ca `val`, GT sau tái mẫu chứa `493/718` (`68.7%`) thành phần liên thông rời rạc cực nhỏ `< 50 mm³`. Ngoài ra, `PP0` (Raw) giữ trung bình `7.35 FP/ca`, nên dùng `multifocal_lesion_recall` của `PP0` làm sàn tuyệt đối khiến mọi cấu hình hậu xử lý dọn nhiễu đều bị loại và tự rơi về `PP0`.
   - *Khắc phục:* Bổ sung `min_gt_lesion_mm3=50.0` (`real_lesion_recall`, `multifocal_real_lesion_recall`), giữ nguyên 5 điều kiện bắt buộc đồng thời trên cả `M2` và `M1` (`dice >`, `hd95_finite <`, `hd95_inf_cases <=`, `fp_components_per_case <`, `empty_prediction_rate <=`), và so sánh `multifocal_real_lesion_recall >= PP2` (`selection_rule = vs_pp2_multifocal`) cùng tùy chọn `--from-ablation` / `--recall-tolerance`.
4. **Xác thực `manifest.json` chéo hệ điều hành (`scripts/run_pipeline.py` — `manifest_matches_signature`):**
   - *Vấn đề:* Checkpoint huấn luyện trên Colab Linux lưu `data_signature = bf527c58...` (đường dẫn `/content/drive/...`), khác với hash `manifest.json` sinh tại Windows local (`667f7c4b...`) dù toàn bộ SHA-256 dữ liệu từng ca trùng khớp.
   - *Khắc phục:* Tái dựng cấu trúc `manifest.json` theo `ref_paths` trong `run_config` của checkpoint để đối chiếu SHA-256; xác nhận tải và chạy `evaluate --ip selected` thành công trên cả `M1_IP3`, `M2_IP3`, `M3_IP3`.
5. **Hoàn thiện Notebook thực nghiệm (`notebooks/Phase4_PostProcessing_Test_Visualization.ipynb`):**
   - Khôi phục toàn bộ văn bản tiếng Việt UTF-8; tự nhận diện đường dẫn local Windows hoặc Colab Drive; chỉnh ngưỡng VRAM `>= 11.5 / >= 5.5 GiB` để RTX 4050 (`6.00 GiB`) nhận đúng cấu hình an toàn (`SW_BATCH_M12=4`, `SW_BATCH_M3=2`, thực tế `evaluation_config.json` của `M1/M2` kế thừa `sw_batch_size=16` và `M3` là `4` từ checkpoint); nâng cấp hàm `run()` stream `stdout/stderr` trực tiếp; bổ sung skip thông minh (`is_eval_done`) và bảng đối chiếu `Raw vs +PP_selected`.
6. **Kiểm thử hồi quy (`tests/test_postprocessing.py`):**
   - Bổ sung `test_oblique_ras_direction_and_ckdtree_hd95_equivalence`, `test_tune_recall_tolerance_allows_minor_recall_dip` (gồm kiểm tra lọc GT `< 50 mm³`), và `test_cross_os_manifest_signature_verification`.
   - Kết quả chạy toàn bộ suite sau sửa lỗi:
     ```text
     .\venv\Scripts\python.exe -m pytest -q -rs --basetemp=.pytest_tmp
     -> 99 passed in 43.87s
     ```

---

## 3. Kết quả thực nghiệm Phase 4A

### 3.1. Tập `Validation` (`177` ca, `sw_overlap = 0.5`) & Khóa cấu hình Hậu xử lý (`tune-val`)

- Chạy `evaluate --split val` cho cả 3 backbone `M1_IP3`, `M2_IP3`, `M3_IP3` trên GPU RTX 4050 (`8.73p`, `8.36p`, `31.67p`), sau đó quét `18` cấu hình `PP0–PP3` trên CPU (`1 giờ 08 phút` cho `M1` & `M2`, ghi ra `outputs/postprocessing/val_ablation.csv`).
- Cấu hình được khóa tại `outputs/postprocessing/postprocessing_config.json`:
  - **`config_id = 8` — `PP3` (`Multifocal-Aware Anatomical CC + 3D Fill Holes`)**
  - Tham số: `threshold = 0.5`, `v_min = 150`, `v_sec = 150`, `alpha = 0.05`, `peak = 0.7`, `r_max = 40`, `selection_rule = vs_pp2_multifocal`, `min_gt_lesion_mm3 = 50.0`.
  - Sau khi khóa, áp dụng `apply --split val` cho cả 3 backbone (`9.8 phút` CPU tổng cộng), bao gồm **`M3_IP3` hoàn toàn không tham gia bước `tune-val`**.

| Backbone | Biến thể | Mean Dice | Median Dice | Mean HD95 (mm) | Median HD95 (mm) | p95 HD95 (mm) | HD95 `inf` | FP / ca | GPU / CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_IP3`** | Raw (`PP0`) | `0.7107` | `0.8244` | `65.96` | `28.23` | `204.70` | `1` | `6.54` | `8.73p` GPU |
| **`M1_IP3`** | **`+PP3 (id=8)`** | `0.7130` (`+0.23%`) | **`0.8686`** (`+4.42%`) | `27.43` (`-58.4%`) | `4.90` (`-82.6%`) | `155.79` | `1` | `0.25` (`-96.2%`) | CPU |
| **`M2_IP3`** | Raw (`PP0`) | `0.7230` | `0.8226` | `64.15` | `41.60` | `201.04` | `1` | `7.35` | `8.36p` GPU |
| **`M2_IP3`** | **`+PP3 (id=8)`** | **`0.7340`** (`+1.10%`) | **`0.8686`** (`+4.60%`) | **`23.66`** (`-63.1%`) | **`4.24`** (`-89.8%`) | **`128.49`** | `1` | `0.28` (`-96.2%`) | CPU |
| **`M3_IP3`** *(unseen)* | Raw (`PP0`) | `0.6818` | `0.7989` | `75.65` | `55.75` | `231.66` | `2` | `7.33` | `31.67p` GPU |
| **`M3_IP3`** *(unseen)* | **`+PP3 (id=8)`** | `0.6906` (`+0.88%`) | `0.8598` (`+6.09%`) | `27.77` (`-63.3%`) | `4.58` (`-91.8%`) | `144.68` | `2` | `0.32` (`-95.6%`) | CPU |

**Chi tiết theo cohort trên `Val` cho quán quân `M2_IP3` (`Raw → +PP3`):**
- `DUKE` (`29` ca): Dice `0.4897 → 0.5282`, HD95 `164.48 → 57.20 mm`, FP `13.97 → 0.69/ca`.
- `ISPY1` (`16` ca): Dice `0.7394 → 0.7630`, HD95 `43.41 → 12.15 mm`, FP `9.13 → 0.13/ca`.
- `ISPY2` (`127` ca): Dice `0.7675 → 0.7707`, `HD95 inf = 1`, `p95 HD95` `158.39 → 95.05 mm`, FP `5.84 → 0.21/ca`.
- `NACT` (`5` ca): Dice `0.8912 → 0.9025`, HD95 `23.07 → 12.37 mm`, FP `1.60 → 0.20/ca`.

---

### 3.2. Tập `Test` khóa (`300` ca, `sw_overlap = 0.5`, `FINAL_MODEL_APPROVED = True`)

Toàn bộ 300 ca `test` đều có **`0` ca dự đoán rỗng (`pred_empty = 0`)** và **`0` ca `HD95 = inf`**, chạy tổng cộng `156.2 phút` GPU (`M1: 37.8p`, `M2: 34.0p`, `M3: 84.4p`) và `22.5 phút` CPU (`M1: 7.6p`, `M2: 8.3p`, `M3: 6.6p`).

| Backbone | Biến thể | Mean Dice | Median Dice | Mean HD95 (mm) | Median HD95 (mm) | p95 HD95 (mm) | HD95 `inf` | FP / ca | Thời gian chạy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_IP3`** | Raw (`PP0`) | `0.6990` | `0.7614` | `91.67` | `72.18` | `237.81` | `0` | `10.99` | `37.8p` GPU (`21.35p` inference) |
| **`M1_IP3`** | **`+PP3 (id=8)`** | **`0.7206`** (`+2.16%`) | **`0.8435`** (`+8.21%`) | `23.23` (`-74.7%`) | **`5.43`** (`-92.5%`) | `147.86` | `0` | **`0.20`** (`-98.2%`) | `7.6p` CPU |
| **`M2_IP3`** | Raw (`PP0`) | `0.6962` | `0.7847` | `79.25` | `52.21` | `219.40` | `0` | `9.90` | `34.0p` GPU (`19.99p` inference) |
| **`M2_IP3`** | **`+PP3 (id=8)`** | `0.7160` (`+1.98%`) | `0.8417` (`+5.70%`) | **`22.21`** (`-72.0%`) | `5.79` (`-88.9%`) | **`118.65`** | `0` | `0.21` (`-97.9%`) | `8.3p` CPU |
| **`M3_IP3`** | Raw (`PP0`) | `0.6547` | `0.7448` | `94.28` | `79.10` | `241.13` | `0` | `10.47` | `84.4p` GPU (`73.91p` inference) |
| **`M3_IP3`** | **`+PP3 (id=8)`** | `0.6685` (`+1.38%`) | `0.8132` (`+6.84%`) | `30.83` (`-67.3%`) | `7.41` (`-90.6%`) | `157.72` | `0` | `0.25` (`-97.6%`) | `6.6p` CPU |

#### Bảng chi tiết theo Cohort và Kích thước trên `Test` (`300` ca)

| Backbone (+PP3) | `DUKE` (`91`) Dice / HD95 | `ISPY1` (`65`) Dice / HD95 | `ISPY2` (`131`) Dice / HD95 | `NACT` (`13`) Dice / HD95 | `Small` (`78`) Dice / HD95 | `Other` (`222`) Dice / HD95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1_IP3` Raw** | `0.5866` / `175.63` | `0.7256` / `34.07` | `0.7565` / `69.27` | `0.7726` / `17.73` | `0.5708` / `104.24` | `0.7440` / `87.26` |
| **`M1_IP3 + PP3`** | `0.6085` / `44.46` | `0.7387` / `14.03` | **`0.7843` / `14.38`** | **`0.7732` / `9.80`** | `0.5564` / `42.49` | **`0.7783`** / `16.46` |
| **`M2_IP3` Raw** | `0.6122` / `135.99` | `0.7320` / `27.84` | `0.7376` / `71.30` | `0.6887` / `19.16` | `0.5577` / `97.12` | `0.7449` / `72.97` |
| **`M2_IP3 + PP3`** | **`0.6264` / `37.27`** | `0.7402` / `14.80` | `0.7712` / `15.70` | `0.6658` / `19.47` | **`0.5606` / `40.22`** | `0.7706` / **`15.89`** |
| **`M3_IP3` Raw** | `0.5098` / `181.91` | `0.7277` / `29.28` | `0.7103` / `73.30` | `0.7436` / `17.40` | `0.4918` / `127.80` | `0.7119` / `82.51` |
| **`M3_IP3 + PP3`** | `0.5214` / `57.28` | **`0.7442` / `13.03`** | `0.7232` / `23.18` | `0.7683` / `11.69` | `0.4978` / `55.47` | `0.7284` / `22.17` |

**Nhận xét định lượng ngắn gọn:**
- `PP3 (config_id=8)` cải thiện nhất quán trên cả 3 kiến trúc ở tập `test` chưa từng thấy lúc chọn ngưỡng: giảm **`67.3%–74.7%` Mean HD95**, giảm **`88.9%–92.5%` Median HD95**, dọn **`97.6%–98.2%` thành phần dương tính giả** và tăng **`+1.38%` đến `+2.16%` Mean Dice** (`+5.70%` đến `+8.21%` Median Dice).
- Sau `PP3`, **`M1_IP3`** đạt Mean/Median Dice tổng thể cao nhất (`0.7206` / `0.8435`), nổi trội ở `ISPY2` và `NACT`; **`M2_IP3`** đạt Mean/p95 HD95 tốt nhất (`22.21 mm` / `118.65 mm`) và dẫn đầu ở `DUKE` (`0.6264 / 37.27 mm`) lẫn nhóm u `small` (`0.5606 / 40.22 mm`); **`M3_IP3`** tiếp tục tụt sau cả về Dice (`0.6685`) lẫn tốc độ suy luận nhưng vẫn hưởng lợi rõ rệt từ `PP3` (`ISPY1` đạt `0.7442 / 13.03 mm`).

---

## 4. Vị trí lưu trữ toàn bộ kết quả (GitHub & Google Drive)

### 4.1. Lưu trực tiếp trên GitHub (`main`)

Các tệp nhẹ (**63 tệp `.csv` / `.json`**, tổng **`341.1 KB`**) đã được mở ngoại lệ trong `.gitignore` (vẫn khóa chặt mọi `*.pt`, `*.nii.gz`, `*.npz`, `*.zip`) và commit lên nhánh `main`:
- `outputs/postprocessing/val_ablation.csv` và `outputs/postprocessing/postprocessing_config.json`
- `outputs/baseline/selected_input.json`
- Với mỗi `M{1,2,3}_IP3`: `run_summary.json`, `resource_profile.json`, `history.csv`, `train_size_threshold.json`
- Với mỗi `{M1,M2,M3}_IP3/{val,val_postprocessed,test,test_postprocessed}`: `metrics.csv`, `metrics_by_cohort.csv`, `metrics_by_size.csv`, `evaluation_config.json`
- Notebook đã chạy đủ cell outputs: `notebooks/Phase4_PostProcessing_Test_Visualization.ipynb`

### 4.2. Đầy đủ artifacts nặng trên Google Drive

Toàn bộ sản phẩm nặng (`2.862` tệp `*_mask.nii.gz` và trọn vẹn `1.431` tệp `*_prob.nii.gz` = `47,08 GiB`) cùng cấu hình hậu xử lý và notebook đã chạy hoàn chỉnh được lưu trên Google Drive (`CS406-IPA/`):

- **Thư mục `phase4a_tva_artifacts/` trên Drive:** [CS406-IPA/outputs/phase4a_tva_artifacts](https://drive.google.com/drive/folders/1ppvfyfpJqhRN-mqKnlyBhkeQ7N_LGDIg)
- **Thư mục `notebooks/` trên Drive:** [CS406-IPA/notebooks](https://drive.google.com/drive/folders/1RRN2LsC3UTVH1CZFohJDeDw-I7ioih2s)
- **Thư mục checkpoints & outputs gốc Stage 1–3b:** [CS406-IPA/outputs/baseline](https://drive.google.com/drive/folders/1jXth04B02v67v7OBkjJ6z0TtqGPSv59e)

| Tệp trên Google Drive | Số tệp bên trong | Dung lượng | Nội dung | Liên kết trực tiếp |
| :--- | :---: | :---: | :--- | :--- |
| `phase4a_masks_all.zip` | `2.862` | `42,80 MB` | Toàn bộ `*_mask.nii.gz` của `M1/M2/M3` trên `val`, `val_postprocessed`, `test`, `test_postprocessed` | [Mở trên Drive](https://drive.google.com/file/d/1xZjnJBXJ0Xpk_Fz2tdG6m4VD973z-2rT/view) |
| `M1_IP3_val_probs.zip` | `177` | `4,67 GiB` | Bản đồ xác suất `*_prob.nii.gz` của `M1_IP3` (`val`) | [Mở trên Drive](https://drive.google.com/file/d/1RAlnxuMYIZVCcCtRLSEZb8XgINWvE2oe/view) |
| `M1_IP3_test_probs.zip` | `300` | `11,29 GiB` | Bản đồ xác suất `*_prob.nii.gz` của `M1_IP3` (`test`) | [Mở trên Drive](https://drive.google.com/file/d/1a7iLfEupXnqtSAoKx3yc-hyFCgCOpRox/view) |
| `M2_IP3_val_probs.zip` | `177` | `4,56 GiB` | Bản đồ xác suất `*_prob.nii.gz` của `M2_IP3` (`val`) | [Mở trên Drive](https://drive.google.com/file/d/1WLLeuvvVeiNUaKpsaZdvRdEAwHlW34-x/view) |
| `M2_IP3_test_probs.zip` | `300` | `11,02 GiB` | Bản đồ xác suất `*_prob.nii.gz` của `M2_IP3` (`test`) | [Mở trên Drive](https://drive.google.com/file/d/1s7LyoFApe5H0tQx-B3lZDvf0MweSJdNY/view) |
| `M3_IP3_val_probs.zip` | `177` | `4,56 GiB` | Bản đồ xác suất `*_prob.nii.gz` của `M3_IP3` (`val`) | [Mở trên Drive](https://drive.google.com/file/d/1w8cBl-tLyhcl1gRKmhQODDNEEhRWjVCS/view) |
| `M3_IP3_test_probs.zip` | `300` | `10,99 GiB` | Bản đồ xác suất `*_prob.nii.gz` của `M3_IP3` (`test`) | [Mở trên Drive](https://drive.google.com/file/d/1Lvt_MKauf1P9KTlf0SzIKUkKcXCNNMxS/view) |
| `val_ablation.csv` | `1` | `8,4 KB` | Bảng quét 18 cấu hình `PP0–PP3` trên `M2` và `M1` (`val`) | [Mở trên Drive](https://drive.google.com/file/d/1Hr3nHDNnqbcfZl7Q7wP6TPLQ7gvMPMY8/view) |
| `postprocessing_config.json` | `1` | `865 B` | Cấu hình `PP3 (config_id=8)` đã khóa kèm SHA-256 kiểm chứng | [Mở trên Drive](https://drive.google.com/file/d/1fCgBbeiueJTiebyjABpSGwDDGvfZ8iTB/view) |
| `Phase4_PostProcessing_Test_Visualization.ipynb` | `1` | `46,3 KB` | Notebook Phase 4A đầy đủ cell outputs đã chạy | [Mở trên Drive](https://drive.google.com/file/d/1HWJa_6lkduLwswldYFYBf9b2bTH8ApX6/view) |

---

## 5. Trạng thái dừng Phase 4A

Đã hoàn tất 100% phạm vi công việc của **`TVA`** (kiểm toán, vá lỗi, tối ưu GPU 6 GB / CPU `cKDTree`, chạy `evaluate` & `postprocessing` trọn vẹn trên `val` 177 ca và `test` 300 ca, đẩy kết quả lên GitHub và Google Drive) và dừng tại đây. Phần **`TVB`** (thống kê Bootstrap/Wilcoxon và trực quan hóa 6 nhóm hình) chưa đụng tới.
