# Hướng dẫn Phân công Triển khai Giai đoạn 4 (`TVA` & `TVB`) — Post-processing, Đánh giá Test & Visualization

Tài liệu này hướng dẫn chi tiết phân công công việc, thiết lập môi trường (`venv` + CUDA GPU/CPU), tải và đồng bộ tài nguyên Google Drive, quy trình kiểm thử và bàn giao cho **2 thành viên (`TVA` và `TVB`)** để hoàn thiện các phần còn lại của đồ án **`SCB-TumorSeg`** theo đúng đặc tả mới tại [`docs/scb_tumorseg_image_preprocessing_plan.md`](scb_tumorseg_image_preprocessing_plan.md).

---

## 1. Bối cảnh & Các ràng buộc bắt buộc

- **Tài liệu phải đọc trước khi bắt đầu:**
  1. [`AGENTS.md`](../AGENTS.md) và [`PROJECT_STATE.md`](../PROJECT_STATE.md) (nắm mốc Git, 13 runs đã hoàn tất và quy ước cập nhật nhật ký).
  2. [`docs/scb_tumorseg_image_preprocessing_plan.md`](scb_tumorseg_image_preprocessing_plan.md) (đặc biệt **Mục 3 — Scope Lock**, **Mục 4 — Post-processing**, **Mục 5 — Giao thức Test**, **Mục 6 — Visualization**).
  3. [`docs/stage1_3_experiment_results.md`](stage1_3_experiment_results.md) (bảng kết quả 13 runs Stage 1–3b).
- **4 quy tắc cứng không được vi phạm:**
  1. **Không huấn luyện thêm mô hình mới** (đã khóa sổ tại 13 runs trên lưới `patch_size = 96³`).
  2. **Không dùng Ensembling** (giữ đánh giá đơn mô hình thuần túy, tính giải thích cao).
  3. **Zero Test Leakage:** Tuyệt đối **KHÔNG** chạy `evaluate --split test` trước khi `TVA` hoàn tất ablation `PP0..PP3` trên 177 ca `validation` và khóa cứng `postprocessing_config.json`.
  4. **Không commit file nặng lên GitHub:** Mọi file `.npz`, `.pt`, `.nii.gz`, `.zip` đều để ở local (`.gitignore`) và lưu trữ/chia sẻ qua **Google Drive**. Chỉ commit mã nguồn, unit tests, notebook, cấu hình `.json`/`.yaml` và bảng kết quả nhẹ `.csv`/`.md`.

---

## 2. Tài nguyên trên Google Drive & Đường dẫn đặt file ở Local

### 2.1. Link tài nguyên Google Drive cần dùng

| Tài nguyên | Mô tả & Dung lượng | Link Google Drive |
| :--- | :--- | :--- |
| **Thư mục gốc dự án** | Toàn bộ cây `CS406-IPA/` | [Google Drive — CS406-IPA](https://drive.google.com/drive/folders/1_R2FBnFZf3N0kXWirW1S9bpbid-Jt14M) |
| **Dữ liệu ảnh đã tiền xử lý** | `full_volume_v1.zip` (`~83.26 GB`, đủ `1.480` `.npz` + `manifest.json`) | [Google Drive — full_volume_v1.zip](https://drive.google.com/file/d/1xgasCBS1Ldwb9B1GYtGxctqKKqgYTVbH/view) |
| **Kho checkpoint & log 13 runs** | `outputs/baseline/` (chứa đủ 13 runs + `selected_input.json`) | [Google Drive — outputs/baseline](https://drive.google.com/drive/folders/1jXth04B02v67v7OBkjJ6z0TtqGPSv59e) |
| ↳ `M1_IP3` *(bắt buộc cho TVA)* | `best.pt` (`357 MB`), `run_summary.json`, `resolved_experiment.json`, `history.csv` | [M1_IP3](https://drive.google.com/drive/folders/1CU0WvYSJIyNik0wkf1cEBhQmFW6FZA7Z) |
| ↳ `M2_IP3` *(bắt buộc cho TVA)* | `best.pt` (`191 MB`), `run_summary.json`, `resolved_experiment.json`, `history.csv` | [M2_IP3](https://drive.google.com/drive/folders/125RmqOEjIMIF1GE9zwLwYl1cj-Z0NRUj) |
| ↳ `M3_IP3` *(bắt buộc cho TVA)* | `best.pt` (`719 MB`), `run_summary.json`, `resolved_experiment.json`, `history.csv` | [M3_IP3](https://drive.google.com/drive/folders/1WPvNEM7GiBnhyH-_Tq4zZcZzI9_46KTx) |
| ↳ `selected_input.json` *(bắt buộc)* | File chốt đầu vào `IP3` (`744 B`) | [selected_input.json](https://drive.google.com/file/d/1uXHo-8WGOPt0UrA1oJPE6NopHFmRh9tj/view) |
| ↳ `D0_context_control` & `M1_IP3_boundary` *(tùy chọn)* | Chỉ tải thêm nếu muốn đối chiếu `HD95` trên `val` | [D0](https://drive.google.com/drive/folders/16qtKJ_J9lQYDdLnA_F-5ILUJqPwM53FV) · [boundary](https://drive.google.com/drive/folders/1uIMT8HxDx8CRUqZzn4Uk2jTA6lRJ5ll5) |
| **Thư mục `outputs/` (nơi upload kết quả)** | Upload kết quả `val/`, `test/`, `postprocessing/`, `analysis/`, `figures/` | [Google Drive — outputs](https://drive.google.com/drive/folders/11aPQw9zs5hlDGIisQSbD_u9NohnEMIgU) |
| **Thư mục `notebooks/` trên Drive** | Chứa `FullVolume_Pipeline_Experiments.ipynb` (Stage 1–3b) | [Google Drive — notebooks](https://drive.google.com/drive/folders/1RRN2LsC3UTVH1CZFohJDeDw-I7ioih2s) |

> **Lưu ý tiết kiệm băng thông:**
> - Các file metadata (`data/raw/clinical_and_imaging_info.xlsx`, `data/raw/train_test_splits.csv`, `data/splits/splits_metadata.csv`) **đã có sẵn trong Git** — không cần tải lại từ Drive.
> - **`TVA`** cần tải `full_volume_v1.zip` (`~83.26 GB`) + 3 bộ checkpoint lõi `M1_IP3`, `M2_IP3`, `M3_IP3` và `selected_input.json` (tổng checkpoint chỉ `~1.27 GB`, **không cần** tải `last.pt` trừ khi resume train).
> - **`TVB`** cần tải các file nhẹ `history.csv` và `run_summary.json` của 13 runs (vài trăm KB) để vẽ **Hình 3**; đối với **Hình 1, 4, 5**, chỉ cần các file `.npz` của 4–6 ca minh họa chọn lọc + thư mục `val/`, `test/`, `postprocessing/` mà `TVA` upload lên Drive sau khi chạy xong (hoặc tải đầy đủ `full_volume_v1.zip` nếu máy còn trống >100 GB SSD).

### 2.2. Đặt file đúng đường dẫn trong thư mục gốc repo ở Local

```text
SCB-TumorSeg/
├── data/
│   ├── processed/
│   │   └── full_volume_v1/              # Giải nén full_volume_v1.zip vào đây
│   │       ├── manifest.json            # Phải có đủ 1.480/1.480 ca, complete: true
│   │       ├── DUKE_001.npz
│   │       └── ...
│   ├── raw/
│   │   └── clinical_and_imaging_info.xlsx   # Đã có sẵn từ Git
│   └── splits/
│       └── splits_metadata.csv              # Đã có sẵn từ Git
└── outputs/
    └── baseline/
        ├── selected_input.json
        ├── M1_IP3/
        │   ├── best.pt
        │   ├── run_summary.json
        │   ├── resolved_experiment.json
        │   └── history.csv
        ├── M2_IP3/ ...
        └── M3_IP3/ ...
```

---

## 3. Hướng dẫn Thiết lập Môi trường `venv` & Cấu hình GPU/CPU

### 3.1. Tạo môi trường ảo `venv` (Python 3.10 – 3.12, khuyến nghị 3.12)

> **Lưu ý cho Windows:** Khuyến nghị clone repo vào đường dẫn **không chứa dấu tiếng Việt hoặc khoảng trắng quá dài** (ví dụ `D:\Projects\SCB-TumorSeg`) để tránh lỗi đọc/ghi đường dẫn Unicode của `SimpleITK` trên Windows.

**Trên Windows PowerShell:**
```powershell
git clone https://github.com/ngmhoang62/CS406-SCB-TumorSeg.git
cd SCB-TumorSeg
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Trên Linux / macOS:**
```bash
git clone https://github.com/ngmhoang62/CS406-SCB-TumorSeg.git
cd SCB-TumorSeg
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

### 3.2. Cài PyTorch hỗ trợ CUDA GPU (Tùy theo GPU từng máy)

1. Kiểm tra phiên bản driver và CUDA tối đa mà máy hỗ trợ:
   ```powershell
   nvidia-smi
   ```
   Quan sát góc trên bên phải mục `CUDA Version: XX.X` (ví dụ `12.6`, `12.8`, `13.2`, ...).
2. Vào [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) lấy lệnh cài tương ứng với đúng `cuXXX` của máy mình (**không copy cứng 1 mã CUDA nếu driver máy thấp hơn**):
   - **Ví dụ cấu hình máy trưởng nhóm (Windows, NVIDIA GeForce RTX 4050 Laptop 6 GB):**
     ```powershell
     pip3 install torch --index-url https://download.pytorch.org/whl/cu132
     ```
   - **Ví dụ máy có driver hỗ trợ CUDA 12.6 hoặc 12.4:** thay `cu132` thành `cu126` hoặc `cu124` (tùy trang chủ PyTorch cung cấp).
3. Cài các thư viện còn lại của dự án **mà không ghi đè bản PyTorch CUDA vừa cài**, đồng thời cài thêm bộ thư viện cho Visualization & Notebook:
   ```powershell
   python -m pip install -r requirements.txt
   python -m pip install matplotlib seaborn scikit-image jupyter ipykernel
   ```
4. Kiểm tra lại GPU nhận đúng CUDA & hỗ trợ `bfloat16`:
   ```powershell
   python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
   ```
   *(Nếu `cuda: False`, kiểm tra lại bước 2 xem `requirements.txt` có lỡ ghi đè sang `torch+cpu` không; cài lại lệnh `pip3 install --force-reinstall torch --index-url .../cuXXX` nếu cần).*

### 3.3. Gợi ý thông số suy luận GPU theo dung lượng VRAM từng máy

> **Phân biệt phần cứng chạy:**
> - **Bước suy luận mạng 3D (`evaluate --split val` / `--split test` xuất `*_prob.nii.gz`):** Chạy trên **GPU** (chỉ tốn `1.8 – 2.6 GiB` VRAM khi bật `bf16` và chỉnh `--sw-batch-size` hợp lý).
> - **Module Post-processing (`PP0..PP3`), Kiểm định thống kê & Visualization:** Chạy **100% trên CPU (`0 GB VRAM`)**, không cần GPU.

| Phần cứng máy cá nhân | `--sw-batch-size` cho `M1 / M2` | `--sw-batch-size` cho `M3` (`SwinUNETR`) | `stitch_on_device` | Ước tính tốc độ thực tế (`val` 177 ca / `test` 300 ca) |
| :--- | :---: | :---: | :---: | :--- |
| **GPU 6 GB** *(VD: RTX 4050 6 GB của trưởng nhóm)* | `4` | `2` | `False` (ghép trên CPU) | `M1/M2`: ~12–15p (`val`) / ~20–25p (`test`); `M3`: ~35–45p (`val`) / ~60–75p (`test`) |
| **GPU 8 GB** *(VD: RTX 3060/4060/4070 8 GB)* | `6` – `8` | `2` – `4` | `False` | Nhanh hơn ~15–25% so với 6 GB |
| **GPU $\ge$ 12 GB** *(VD: RTX 3060 12 GB / 4080 / Colab L4)* | `8` – `16` | `4` | `True` | Nhanh hơn ~30–50% |

---

## 4. Phân công Công việc Chi tiết (`TVA` & `TVB`)

Thiết kế phân công tách bạch hoàn toàn các file mã nguồn để **`TVA` và `TVB` có thể code song song trên 2 nhánh Git riêng mà không xung đột (zero merge conflict)**, sau đó ghép nối vào chung 1 **Notebook thực nghiệm chính**: `notebooks/Phase4_PostProcessing_Test_Visualization.ipynb`.

---

### 4.1. Nhiệm vụ của `TVA` — Inference tối ưu GPU 6–8 GB, Module Post-processing 3D (CPU) & Chấm `val` / `test`

#### A. Các file cần chỉnh sửa / tạo mới
1. **Chỉnh sửa `scripts/run_pipeline.py` (tối ưu lệnh `evaluate` cho GPU 6–8 GB):**
   - Bổ sung cờ CLI `--sw-batch-size` (tùy chọn override `sw_batch_size` lưu trong `best.pt`, mặc định dùng giá trị trong checkpoint để giữ tương thích ngược; **không** thay đổi cấu trúc hash `evaluation_config.json` làm hỏng so sánh giữa các run).
   - Bổ sung tùy chọn `--use-amp` / bật `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` khi GPU hỗ trợ `bf16` lúc `evaluate` để giảm ~50% VRAM và tăng tốc ~2×.
   - Tự động đặt `stitch_on_device = (device.type == "cuda" and total_vram_gb >= 10.0)` để tránh CUDA OOM trên GPU 6–8 GB ở các ca `DUKE` 2-vú lớn (`176×361×361`).
2. **Tạo mới module hậu xử lý thuần CPU `src/postprocessing/`:**
   - `src/postprocessing/__init__.py`
   - `src/postprocessing/pipeline.py`: cài đặt trọn vẹn **4 bậc hậu xử lý** đúng theo Mục 4.3 đặc tả [`docs/scb_tumorseg_image_preprocessing_plan.md`](scb_tumorseg_image_preprocessing_plan.md#L77-L87), chạy hoàn toàn bằng `numpy` + `scipy.ndimage` trên CPU (`0 GB VRAM`):
     - **`PP0` (Raw):** `prob >= 0.5`.
     - **`PP1` (Threshold / 3D Hysteresis):** hỗ trợ ngưỡng đơn `tau` và ngưỡng trễ 2 mức `(tau_high, tau_low)` với 26-connectivity (`ndi.binary_propagation`).
     - **`PP2` (LCC + 3D Fill Holes):** giữ duy nhất thành phần liên thông $C_1$ có **tổng xác suất tích lũy $\sum_{i \in C} p_i$ lớn nhất** + `ndi.binary_fill_holes`.
     - **`PP3` (Multifocal-Aware Anatomical CC + 3D Fill Holes):** giữ khối chính $C_1$ (có fallback giữ cụm $\sum p_i$ cao nhất nếu mọi cụm `< V_min` để không sinh mask rỗng `HD95 = inf`), chỉ giữ thêm ổ phụ $C_k$ khi thỏa đồng thời: (1) $\text{Vol}(C_k) \ge V_{\text{sec}}$ và $\ge \alpha \cdot \text{Vol}(C_1)$, (2) $\max_{i \in C_k} p_i \ge \tau_{\text{peak}}$, (3) khoảng cách bề mặt tới $C_1 \le R_{\max} \in [40, 60]\text{ mm}$ và **không vượt mặt phẳng dọc giữa sang vú đối diện** trên ảnh 2 vú (`bilateral_mri`), sau đó `binary_fill_holes` 3D.
3. **Tạo mới CLI hậu xử lý `scripts/run_postprocessing.py`:**
   - Lệnh `tune-val`: quét lưới cấu hình `PP0`, `PP1`, `PP2`, `PP3` trên thư mục `outputs/baseline/M2_IP3/val/*_prob.nii.gz` (và kiểm tra chéo trên `M1_IP3/val/`), xuất bảng so sánh `outputs/postprocessing/val_ablation.csv` (đủ `Dice`, `hd95_finite`, `hd95_inf_cases`, `fp_components_per_case`, `lesion_recall`) và lưu cấu hình tốt nhất vào **`outputs/postprocessing/postprocessing_config.json`** (`PP_selected`).
   - Lệnh `apply`: đọc `postprocessing_config.json`, áp `PP_selected` lên `val` hoặc `test` của từng mô hình (`M1_IP3`, `M2_IP3`, `M3_IP3`), xuất ra `outputs/baseline/<MODEL>_IP3/<split>_postprocessed/` gồm: `<CASE_ID>_mask.nii.gz`, `metrics.csv`, `metrics_by_cohort.csv`, `metrics_by_size.csv`, và `evaluation_config.json` (tương thích 100% với `scripts/compare_experiments.py`).
4. **Tạo mới bộ unit tests `tests/test_postprocessing.py`:**
   - Kiểm tra từng bậc `PP0..PP3` trên volume 3D tổng hợp: (i) hysteresis nối rìa mờ và xóa đốm nhiễu cô lập; (ii) chọn $C_1$ theo $\sum p_i$ thắng mảng nhiễu xác suất thấp; (iii) fallback không tạo mask rỗng; (iv) `PP3` giữ ổ phụ hợp lệ trong bán kính $R_{\max}$ cùng bán cầu vú và xóa đốm nhiễu ở vú đối diện / xa quá $R_{\max}$; (v) `binary_fill_holes` lấp lõi hoại tử 3D; (vi) CLI `evaluate --sw-batch-size` và `run_postprocessing.py` chạy thông suốt trên dữ liệu tổng hợp.
5. **Khởi tạo Phần A của Notebook thực nghiệm chính `notebooks/Phase4_PostProcessing_Test_Visualization.ipynb`:**
   - Cell 1: Kiểm tra môi trường (`torch`, GPU VRAM, tự chọn `SW_BATCH_M12`, `SW_BATCH_M3` theo VRAM, kiểm tra `manifest.json` và 3 checkpoint).
   - Cell 2 (GPU): Chạy `evaluate --split val` cho `M1_IP3`, `M2_IP3`, `M3_IP3` (tùy chọn thêm `D0` và `M1_IP3_boundary` nếu muốn đối chiếu thêm `HD95` trên `val`).
   - Cell 3 (100% CPU): Chạy `scripts/run_postprocessing.py tune-val` → in bảng Ablation `PP0..PP3` và khóa `outputs/postprocessing/postprocessing_config.json` (`PP_selected`).
   - Cell 4 (GPU — **chỉ chạy 1 lần sau khi Cell 3 đã chốt `PP_selected`**): Chạy `evaluate --split test` cho `M1_IP3`, `M2_IP3`, `M3_IP3`.
   - Cell 5 (100% CPU): Chạy `scripts/run_postprocessing.py apply --split test` cho cả 3 backbone để xuất `test_postprocessed/`.

#### B. Kiểm thử bắt buộc của `TVA` sau khi code xong
```powershell
python -m pytest -q -rs
python scripts/run_pipeline.py smoke-test --improvements --device cuda   # hoặc --device cpu nếu test nhanh
```
**Tiêu chí đạt:** 100% tests cũ (`92 passed`) + toàn bộ test mới trong `tests/test_postprocessing.py` đều **`PASSED`**, `smoke-test --improvements` trả **`[PASS]`** không lỗi.

#### C. Kết quả mong muốn (`TVA Deliverables`)
- Mã nguồn + tests sạch, pass 100% trên nhánh Git của `TVA`.
- File `outputs/postprocessing/val_ablation.csv` và `outputs/postprocessing/postprocessing_config.json`.
- Thư mục đánh giá đầy đủ (chứa `*_prob.nii.gz`, `*_mask.nii.gz`, `metrics.csv`, `metrics_by_cohort.csv`, `metrics_by_size.csv`, `evaluation_config.json`) cho 3 backbone `M1_IP3`, `M2_IP3`, `M3_IP3` ở cả `val/`, `val_postprocessed/`, `test/`, `test_postprocessed/`.

---

### 4.2. Nhiệm vụ của `TVB` — Kiểm định thống kê, Phân tích phân nhóm lâm sàng & Hệ thống 6 nhóm Visualization

#### A. Các file cần tạo mới / bổ sung
1. **Tạo mới module thống kê & phân nhóm `src/evaluation/statistics.py` và CLI `scripts/run_statistical_analysis.py`:**
   - Đọc `metrics.csv` của cặp `Raw` vs `+ PP_selected` và các cặp backbone (`M1_IP3`, `M2_IP3`, `M3_IP3`), nối với `data/raw/clinical_and_imaging_info.xlsx` và `data/splits/splits_metadata.csv`.
   - Tính bảng tổng hợp chuẩn bài báo (**Bảng 2 & Bảng 3**):
     - `Dice` (`mean ± SD`, `median [IQR]`), `HD95` hữu hạn (`mean`, `median [IQR]`, `p95`), số ca `HD95 = inf` / tỷ lệ dự đoán rỗng, `fp_components_per_case`, `lesion_recall`.
     - Kiểm định ghép cặp theo bệnh nhân: phối hợp với [`scripts/compare_experiments.py`](../scripts/compare_experiments.py) tính **cohort-stratified paired bootstrap `2.000` lần (`95% CI` của `ΔDice`)** + bổ sung kiểm định phi tham số **Wilcoxon signed-rank** (`scipy.stats.wilcoxon`) cho cả `Dice` và `HD95`.
     - Phân rã theo các trục có độ phủ thực tế $\ge 91.8\%$: **Cohort** (`DUKE`, `ISPY1`, `ISPY2`, `NACT`), **Kích thước u** (`small` $\le Q_{25}^{\text{train}}$ vs `other`), **Đa ổ** (`unifocal` vs `multifocal_cancer`), **Trường nhìn & thiết bị** (`bilateral_mri`, `field_strength`, `manufacturer`), và **Lâm sàng** (`tumor_subtype`, nhóm `age`). *(Không dùng `breast_density` làm trục chính vì khuyết 96,4%).*
   - Xuất toàn bộ bảng kết quả vào **`outputs/analysis/`** (gồm `table1_val_pp_ablation.csv`, `table2_test_main.csv`, `table3_test_subgroups.csv`, `paired_tests.csv`, và bản `summary_tables.md` sẵn sàng dán vào báo cáo).
2. **Tạo mới module trực quan hóa `src/visualization/` và CLI `scripts/generate_figures.py` (chạy 100% CPU):**
   - `src/visualization/__init__.py`
   - `src/visualization/figures.py` & `src/visualization/render3d.py`
   - `scripts/generate_figures.py`: tự động xuất đủ **6 nhóm hình chất lượng cao (300 DPI, font rõ ràng, chú thích tiếng Anh/Việt nhất quán)** vào **`outputs/figures/`** theo đúng Mục 6 đặc tả [`docs/scb_tumorseg_image_preprocessing_plan.md`](scb_tumorseg_image_preprocessing_plan.md#L118-L137):
     1. `fig1_input_physics.png`: 4 cột (`Z(Pre)` | `Z(Post1)` | `Signed Sub RdBu` | `GT Contour` + zoom-in) trên 2 ca đối lập + biểu đồ KDE/Histogram phân tách u vs nền.
     2. `fig2_pipeline_overview.png`: Sơ đồ kiến trúc & luồng Pipeline đầu-cuối 1 trang (có thể vẽ sạch bằng `matplotlib` patches/Graphviz hoặc xuất từ diagram vector).
     3. `fig3_learning_curves_ablation.png`: 3 panel — (A) `IP1/IP2/IP3`, (B) `M1/M2/M3` gắn dấu `★` tại `best_epoch`, (C) biểu đồ thanh ngang `Δ Val Dice` của 7 biến thể cải tiến âm tính so với `M1_IP3` và `D0`.
     4. `fig4_test_error_maps.png`: Bản đồ sai số (`TP = Xanh lá`, `FP = Đỏ`, `FN = Vàng/Xanh dương`, kèm số `Dice` & `HD95`) trên **4 ca `Test` tiêu biểu**: u lớn rõ, u nhỏ ($\le Q_{25}$), u đa ổ/biên phức tạp, và **1 failure case** (6 cột: `Post1`, `Sub`, `GT`, `M1_IP3`, `M2_IP3 Raw`, `M2_IP3 + PP`).
     5. `fig5_postprocessing_2d_3d.png`: So sánh `Probability Heatmap (inferno)` → `PP0 Raw` (khoanh đốm FP xa làm vọt `HD95`) → `PP2 LCC` vs `PP3 Multifocal-Aware` kèm dựng lưới 3D (`skimage.measure.marching_cubes`) chồng GT bán trong suốt với dự đoán.
     6. `fig6_subgroup_fairness.png`: Boxplot/Violin ghép cặp `Raw vs + PP_selected` (`Dice` & `HD95`) theo Cohort, Kích thước/Đa ổ, Bilateral vs Unilateral MRI, và Tumor Subtype / Nhóm tuổi.
3. **Tạo mới bộ unit tests `tests/test_statistics_and_viz.py`:**
   - Kiểm tra tính đúng của `Wilcoxon`, `median [IQR]`, xử lý `HD95 = inf` (không làm `mean` thành `inf` khi báo `hd95_finite`), join metadata không làm mất/trùng bệnh nhân.
   - Smoke-test render toàn bộ 6 hàm vẽ hình bằng dữ liệu tổng hợp nhỏ vào thư mục tạm `tmp_path`, khẳng định mỗi file `.png` được tạo thành công và kích thước `> 0 bytes`.
4. **Hoàn thiện Phần B của Notebook thực nghiệm chính `notebooks/Phase4_PostProcessing_Test_Visualization.ipynb`:**
   - Cell 6 (100% CPU): Chạy `scripts/run_statistical_analysis.py` và hiển thị đẹp 3 bảng kết quả cuối cùng trong notebook.
   - Cell 7 (100% CPU): Chạy `scripts/generate_figures.py` và hiển thị trực tiếp đủ 6 hình inline để trưởng nhóm duyệt.

#### B. Kiểm thử bắt buộc của `TVB` sau khi code xong
```powershell
python -m pytest -q -rs
```
**Tiêu chí đạt:** Toàn bộ test của repo (test nền + test `TVA` + `tests/test_statistics_and_viz.py`) **`PASSED` 100%** trên CPU.

#### C. Kết quả mong muốn (`TVB Deliverables`)
- Mã nguồn + tests sạch, pass 100% trên nhánh Git của `TVB`.
- Thư mục `outputs/analysis/` chứa đầy đủ bảng CSV & `summary_tables.md` kèm giá trị `95% CI` và `p-value` Wilcoxon.
- Thư mục `outputs/figures/` chứa đủ 6 file hình độ phân giải 300 DPI rõ nét, sẵn sàng chèn vào báo cáo và slide thuyết trình.

---

## 5. Tổng hợp Cây File Mới / Sửa & Vị trí Upload lên Google Drive

### 5.1. Danh sách file Git (commit & tạo Pull Request lên GitHub)

| Thành viên | File tạo mới / chỉnh sửa | Ghi chú |
| :---: | :--- | :--- |
| `TVA` | `scripts/run_pipeline.py` *(sửa)* | Thêm `--sw-batch-size`, `bf16` AMP và auto `stitch_on_device` cho `evaluate` |
| `TVA` | `src/postprocessing/__init__.py`, `src/postprocessing/pipeline.py` *(mới)* | 4 bậc `PP0..PP3` chạy thuần CPU |
| `TVA` | `scripts/run_postprocessing.py` *(mới)* | CLI `tune-val` và `apply` |
| `TVA` | `tests/test_postprocessing.py` *(mới)* | Unit & regression tests cho hậu xử lý và `evaluate` |
| `TVA` + `TVB` | `notebooks/Phase4_PostProcessing_Test_Visualization.ipynb` *(mới)* | Notebook thực nghiệm chính (Phần A: `TVA`, Phần B: `TVB`) |
| `TVB` | `src/evaluation/statistics.py`, `scripts/run_statistical_analysis.py` *(mới)* | Thống kê ghép cặp (Bootstrap + Wilcoxon) & phân rã phân nhóm |
| `TVB` | `src/visualization/__init__.py`, `figures.py`, `render3d.py`, `scripts/generate_figures.py` *(mới)* | Bộ 6 nhóm hình báo cáo 300 DPI |
| `TVB` | `tests/test_statistics_and_viz.py` *(mới)* | Unit & smoke tests cho thống kê và render ảnh |
| `TVA` + `TVB` | `PROJECT_STATE.md` *(cập nhật)* | Cập nhật tiến độ, kết quả kiểm thử hoặc trạng thái fallback (bắt buộc theo `AGENTS.md`) |

### 5.2. Cấu trúc Upload kết quả nặng lên Google Drive

Sau khi chạy xong thực nghiệm, upload các thư mục kết quả (không đưa vào Git) vào đúng thư mục **[CS406-IPA/outputs/](https://drive.google.com/drive/folders/11aPQw9zs5hlDGIisQSbD_u9NohnEMIgU)** trên Google Drive:

```text
CS406-IPA/
├── notebooks/
│   └── Phase4_PostProcessing_Test_Visualization.ipynb   # Bản notebook đã có đủ cell outputs
└── outputs/
    ├── baseline/
    │   ├── M1_IP3/
    │   │   ├── val/                   # TVA upload sau Bước 1 (GPU)
    │   │   ├── val_postprocessed/     # TVA upload sau Bước 2 (CPU)
    │   │   ├── test/                  # TVA upload sau Bước 3 (GPU)
    │   │   └── test_postprocessed/    # TVA upload sau Bước 3 (CPU)
    │   ├── M2_IP3/  (tương tự)
    │   └── M3_IP3/  (tương tự)
    ├── postprocessing/
    │   ├── val_ablation.csv           # TVA upload
    │   └── postprocessing_config.json # TVA upload (PP_selected đã khóa)
    ├── analysis/                      # TVB upload (bảng CSV + summary_tables.md + paired_tests.csv)
    └── figures/                       # TVB upload (fig1..fig6 độ phân giải 300 DPI)
```

---

## 6. Quy trình Fallback nếu máy `TVA` hoặc `TVB` KHÔNG chạy được GPU

Nếu laptop của thành viên **không có GPU rời NVIDIA** hoặc gặp trục trặc không cài được CUDA:

1. **Vẫn triển khai hoàn chỉnh 100% mã nguồn, unit tests và notebook** đúng theo phân công ở Mục 4 (toàn bộ code của `TVB` và toàn bộ module `src/postprocessing/` của `TVA` đều là **code thuần CPU**, không hề phụ thuộc GPU).
2. **Chạy pass toàn bộ kiểm thử bằng CPU** để chứng minh code chạy đúng logic không lỗi cú pháp/runtime:
   ```powershell
   python -m pytest -q -rs
   python scripts/run_pipeline.py smoke-test --device cpu
   ```
   *(Với `TVB`, có thể chạy smoke-test sinh đủ 6 hình bằng dữ liệu giả lập hoặc 1–2 ca mẫu mà không cần GPU).*
3. **Để nguyên phần chạy thực nghiệm full GPU (`evaluate --split val` / `--split test` trên 177/300 ca):** Không cố chạy full 177–300 ca 3D trên CPU vì sẽ mất hàng giờ và dễ nghẽn máy.
4. **Cập nhật [`PROJECT_STATE.md`](../PROJECT_STATE.md) để báo cáo tình hình rõ ràng**, ghi đủ 4 ý:
   - Danh sách file đã triển khai và nhánh Git/PR đã đẩy lên.
   - Kết quả chạy `pytest` và `smoke-test --device cpu` (ví dụ: `XX passed`).
   - Lý do chưa chạy được bước GPU (`không có GPU rời` / `lỗi CUDA driver ...`).
   - Ghi chú bàn giao: *"Chờ trưởng nhóm kiểm tra code và chạy bước GPU `evaluate --split val/test` trên máy có GPU (RTX 4050 6 GB hoặc Colab L4)."*
