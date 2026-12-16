# PROJECT_STATE.md — Nhật ký trạng thái & bàn giao kỹ thuật (`SCB-TumorSeg`)

Tài liệu ghi vết toàn bộ thay đổi mã nguồn, tối ưu phần cứng, trạng thái dữ liệu và thực nghiệm kể từ điểm bàn giao ban đầu tại commit **`fc64a831c09a8ca79083918682c411135a481910`** trên nhánh `main` (`https://github.com/ngmhoang62/CS406-SCB-TumorSeg.git`).

---

## 1. Mốc Git & Trạng thái đồng bộ hiện tại

- **Mốc bàn giao gốc (`baseline`):** `fc64a831c09a8ca79083918682c411135a481910` (`docs: simplify project README`, pipeline `full_volume_v1`).
- **Mốc PR #4 của nhóm (`TV2`):** **`4dd8aff`** (`Merge pull request #4 from ngmhoang62/TV2`, đã tích hợp vào `main`).
- **Trạng thái Git (`main`):** Đã merge `TVA_phase_4` (`2586272`), hoàn tất kiểm toán/vá lỗi, chạy xong toàn bộ Phase 4A (`val` + `PP3` + `test`) và đẩy đồng bộ lên `origin/main` cùng Google Drive. Chuỗi commit Phase 4A sau `2586272`:
  1. **`27490c0`** — `fix(eval): support cross-OS manifest signature and fast cKDTree HD95/PP3 postprocessing`
  2. **`dce7749`** — `chore(notebooks): fix Phase 4 TVA notebook UTF-8, 6GB VRAM batching, live streaming, and save val/test outputs`
  3. **`5607741`** — `results(phase4a): track lightweight val/test metrics and locked PP3 postprocessing config`
  4. *Commit kế tiếp:* `docs: add Phase 4A TVA execution report with Drive links and update PROJECT_STATE` (`docs/phase4a_tva_execution_report.md`, `PROJECT_STATE.md`).
- **Dữ liệu cục bộ không đưa vào Git (`.gitignore`):** `data/metadata/conditioning_metadata_v1.csv`, `data/metadata/conditioning_metadata_v1.audit.json`.

### Chuỗi commit bổ sung sau `4dd8aff` (`Stage 3b — tối ưu L4 & tổng kết`)

1. **`7074df8`** — `fix(datasets): fix float16 context resize, optimize CasePatches crop, and preserve metadata defaults`
2. **`216f9bc`** — `perf(engine): restore GPU sliding-window stitching, float32 casts, and case_first RAM budget`
3. **`df9ecfd`** — `test(context): add float16 cache and RAM budget regression test for case_before_crop`
4. **`27952f9`** — `chore(notebooks): add Stage 3b five-branch runs and recursive checkpoint sync to Colab notebook`
5. **`fda21ed`** — `docs: add Stage 1-3b experiment report, project state, AGENTS rules, and update README`
6. **`ad4949a`** — `docs(spec): finalize pipeline spec with scope lock, post-processing, test evaluation, and visualization`
7. *Commit phân công & đồng bộ notebook (`12-12-2026`):* cập nhật `notebooks/FullVolume_Pipeline_Experiments.ipynb` từ Drive (đủ output Stage 3b), thêm `docs/phase4_delegation_tva_tvb.md` & cập nhật `PROJECT_STATE.md`.

### Bốn commit trong phạm vi nhánh làm việc hiện tại (`fc64a83..92cfb91`)

1. **`35be740`** — `perf(datasets): optimize float16 RAM caching, O(1) patch cropping, val workers, and boundary bbox`
2. **`f717cdf`** — `feat(engine): add early stopping, grad accumulation, RAM-safe caching, GPU stitching, and GMT+7 logging`
3. **`e6be96c`** — `test: add regression tests for caching, early stopping, grad accum, skip, and boundary equivalence`
4. **`92cfb91`** — `chore(notebooks): add Colab full-volume CLI experiment notebook with Stage 1-3 outputs`

---

## 2. Chi tiết các thay đổi & tối ưu đã thực hiện sau `fc64a83`

### 2.1. Dữ liệu & Tiền xử lý tại runtime (`src/datasets/mama_mia.py`, `src/datasets/boundary.py`)
- **Nén cache RAM dạng `float16` / `uint8` (`cache_dtype="float16"`):** Giảm ~50% RAM hệ thống khi cache toàn bộ/một phần 1.003 ca train + 177 ca val vào RAM Colab (`53 GB`), chuyển lại sang `float32` ở bước cắt patch trước khi đưa vào model.
- **Kiểm tra mask nhị phân nhanh:** Thay `np.isin(mask, [0, 1])` bằng phép toán vector `(mask == 0) | (mask == 1)`.
- **Cắt patch $O(1)$ (`PrecomputeFgCoordsd` + `FastRandCropByPosNegLabeld`):** Tính trước tọa độ foreground (`int16`) một lần lúc cache sau `SpatialPadd`, tránh quét lại 20+ triệu voxel nền ở mỗi epoch; truyền `copy_cache=False` để không nhân bản tensor trong RAM.
- **Tách riêng worker cho `val_loader` (`val_num_workers=0`, `pin_memory` chỉ bật cho `train`):** Ngăn việc phát sinh thêm 4 `persistent_workers` từ Epoch 5 khiến RAM chạm ngưỡng `50.0 / 53.0 GB` trên Colab L4.
- **Tối ưu `boundary_from_mask` (`src/datasets/boundary.py`):** Chỉ chạy `maximum_filter`/`minimum_filter` trên bounding box chặt bao quanh mask (`+ radius`), kết quả **khớp từng bit** với bản chạy toàn thể tích nhưng nhanh hơn ~6 lần (`623.4 ms → 106.36 ms` trên `DUKE_001.npz`), có ích trực tiếp khi ~55% ca chưa cache RAM của biến thể `boundary` phải tính lại nhãn biên theo epoch.

### 2.2. Huấn luyện, Suy luận & Điều phối CLI (`configs/`, `src/engine/`, `src/utils/`, `scripts/run_pipeline.py`)
- **Đảm bảo tương thích ngược trong `configs/default_config.yaml`:** Chỉ bổ sung các khóa mặc định an toàn (`training.{cache_dtype: float32, val_interval: 1, save_last_every: 1, early_stopping_patience: 0, early_stopping_min_epochs: 0}`, `inference.sw_overlap: 0.5`).
- **Tăng tốc GPU & giữ chính xác số học trong `src/engine/trainer.py`:**
  - Bật `cudnn.benchmark`, TF32 (`matmul.allow_tf32`, `cudnn.allow_tf32`), truyền tensor `non_blocking=True`, cộng dồn `loss_sum`/`dice_sum` ngay trên GPU.
  - Hỗ trợ `val_interval`, `save_last_every`, và Early Stopping (`early_stopping_patience`, `early_stopping_min_epochs`, khóa điều kiện `last_epoch < epochs` để không đánh dấu nhầm ở epoch cuối).
  - Hỗ trợ `grad_accum_steps` (chia loss theo từng micro-batch window thực tế kể cả batch lẻ cuối epoch, vẫn log `train_loss` gốc chưa chia) — giúp `M3` (`batch=4, accum=2`) và `dual-gated` (`batch=4, accum=2`) giữ nguyên `effective batch = 8` trên L4 `22 GB VRAM`.
- **Ghép sliding window trên GPU (`src/engine/inference.py`):** Thêm `stitch_on_device=False` vào `predict_logits` (khi `cuda`, thử ghép trực tiếp trên VRAM và tự động fallback về CPU nếu gặp `torch.cuda.OutOfMemoryError`).
- **Tiện ích log GMT+7 (`src/utils/config.py`):** Thêm `GMT7` và `now_gmt7()` (`dd-mm-yyyy HH:MM:SS`) gắn vào log trainer, evaluate và CLI notebook.
- **Tối ưu `scripts/run_pipeline.py`:**
  - `_resolve_cache_rate`: tự động giới hạn tỷ lệ cache RAM theo `psutil.virtual_memory()` (trên L4 `53 GB`: `IP1/IP2 = 1.0`, `IP3 = 0.55–0.64`, `IP3 + boundary = 0.45`).
  - `_is_completed_run`: cho phép `select-input` và `load_run`/`evaluate` chấp nhận các run đã dừng sớm hợp lệ.
  - Kiểm tra `[SKIP]` qua `run_summary.json` **trước khi** gọi `build_loaders()` để tránh mất ~4 phút nạp cache vô ích khi skip run đã xong.
  - Thêm cờ CLI `--batch-size`, `--grad-accum`, `--sw-batch-size` (chỉ chèn vào `cfg` khi được truyền, giữ nguyên `run_config` tương thích với các checkpoint trước đó) và dùng `AdamW(..., fused=True)` trên CUDA.

### 2.3. Kiểm thử hồi quy (`tests/test_baseline.py`, `tests/test_improvements.py`)
- Bộ test sau cùng trước khi tạo 2 file tài liệu này đạt **`51 passed` (27.48s)** bằng `pytest` và **`[PASS]` 8/8 cấu hình** bằng `scripts/run_pipeline.py smoke-test --improvements` (trên GPU local).
- Các ca kiểm thử mới bổ sung:
  - `test_float16_cache_fast_crop_and_val_interval_with_early_stopping`
  - `test_gmt7_timestamp_and_ram_safe_cache_rate`
  - `test_grad_accum_val_workers_and_instant_skip`
  - `test_boundary_from_mask_matches_full_volume_reference`

### 2.4. Notebook thực nghiệm Colab (`notebooks/FullVolume_Pipeline_Experiments.ipynb`)
- Thiết kế gồm **12 cells**, giải nén thẳng `full_volume_v1.zip` (`83.26 GB`, `ZIP_STORED`) từ Google Drive sang SSD cục bộ Colab `/content/scb_data/` và đồng bộ `manifest.json['signature']`.
- Tự nhận diện phần cứng (`A100 80GB`, `A100 40GB`, `L4 24GB`), tạo `outputs/baseline/colab_runtime_config.yaml`, tự áp `M3_EXTRA_ARGS` (`batch=4, grad_accum=2, sw_batch=4` trên L4) và `DUAL_GATED_EXTRA_ARGS` (`batch=4, grad_accum=2, sw_batch=8` trên L4).
- Đã tách Cell 9 (`fv-sync-09`, đồng bộ `os.sync()` + in kích thước và thời gian sửa cuối GMT+7 của mọi `best.pt`) và Cell 10 (`fv-unassign-10`, ngắt GPU runtime) để kiểm tra Drive trước khi giải phóng máy.
- Bản notebook lưu trong repo đã tải lại từ Drive sau khi hoàn tất Stage 3 (`12 cells`, `7 cells` có output), và sau đó được mở rộng lên **13 cells** cho Stage 3b (`4dd8aff` + tối ưu L4).

### 2.5. Tích hợp PR #4 (`4dd8aff` — nhánh `TV2`) & Tối ưu L4 cho Stage 3b
- **Sinh sidecar timing metadata cục bộ:** Chạy `scripts/prepare_conditioning_metadata.py` tạo `data/metadata/conditioning_metadata_v1.csv` và `.audit.json` (**1.480 ca**, **1.448 observed**, `sidecar_sha256: 4801a7aeb2003792b2ade7e5815a17dd83d153f15ef5fff0f401af6f8bec2e52`).
- **6 bản vá lỗi & tối ưu cho Colab L4 (`22.03 GB VRAM` / `53.0 GB RAM`) sau khi pull `4dd8aff`:**
  1. `src/datasets/context.py`: Ép `.float()` trước CPU `F.interpolate(..., mode="trilinear")` trong `resize_global` (sửa lỗi crash `Half` khi bật `cache_dtype="float16"`); thay MONAI `RandCropByPosNegLabeld` + `MetaTensor` trong `CasePatches` bằng pure-PyTorch `F.pad` + cắt patch $O(1)$ từ tọa độ foreground và trả về `float32` (`104.3 ms`/ca trên `DUKE_001.npz`, `mutated_cache=False`).
  2. `src/datasets/metadata.py`: Đặt mặc định `conditioning_metadata_csv = "data/metadata/conditioning_metadata_v1.csv"` khi khóa này vắng mặt trong `paths`, giữ nguyên tương thích `canonical_run` với 8 checkpoint Stage 1–3.
  3. `src/engine/inference.py`: Khôi phục `stitch_on_device=True` ép `float32` `non_blocking=True` trên CUDA kèm tự động fallback về CPU khi gặp `OutOfMemoryError`.
  4. `src/engine/trainer.py`: Xóa các dòng `reset_peak_memory_stats`/`train_start` bị lặp; ép `global_images` và `metadata` sang `float32` `non_blocking=True` trong `forward_patches`.
  5. `scripts/run_pipeline.py`: Bổ sung dự phòng RAM cho `case_first` trong `_resolve_cache_rate` (`total - 27, avail - 21` → `cache_rate ~ 0.42` trên L4 `53 GB` cho `D0`/`D1`), thêm cờ `--outputs-dir` và `--spatial-transform-mode`, khôi phục `stitch_on_device=(device.type == "cuda")` + `.cpu().numpy()`.
  6. `requirements.txt` & `tests/test_global_context.py`: Khôi phục `monai>=1.4,<1.6` (khớp Colab `1.5.2`) và bổ sung test `test_case_before_crop_float16_cache_and_ram_budget`.
- **Notebook `notebooks/FullVolume_Pipeline_Experiments.ipynb` (13 cells):** Bổ sung `GLOBAL_CONTEXT_EXTRA_ARGS = []` ở Cell 3, chèn **Cell 7b (`fv-stage3b-07b`)** chạy 5 nhánh mới (`cse`, `meta-concat`, `meta-film`, `D0_context_control`, `global-context`), và nâng cấp Cell 9 sang `rglob("best.pt")` để quét cả thư mục lồng nhau như `D0_context_control/M1_IP3/`.
- **Kiểm thử local trước khi chạy Stage 3b:** `.\venv\Scripts\python.exe -m pytest -q -rs --basetemp=.pytest_tmp` đạt **`92 passed` (38.75s)**; `scripts/run_pipeline.py smoke-test --improvements` trên CUDA đạt **`[PASS]` 13/13 cấu hình** (`5` baseline + `8` biến thể cải tiến).
- **Đồng bộ Google Drive:** Đã đồng bộ **27 file** mới/cập nhật lên `CS406-IPA/` để chạy trực tiếp Cell 7b trên Colab Pro L4.
- **Quy ước vận hành (`AGENTS.md`):** Tạo [`AGENTS.md`](AGENTS.md) ở gốc repo quy định thói quen luôn đọc [`PROJECT_STATE.md`](PROJECT_STATE.md) đầu mỗi yêu cầu và cập nhật lại ngay sau khi hoàn tất thay đổi.
- **Hoàn thiện đặc tả Pipeline (`docs/scb_tumorseg_image_preprocessing_plan.md`):** Mở rộng từ "mask tạm" thành đặc tả đầu-cuối hoàn chỉnh gồm:
  - **Mục 4 (Post-processing 3D trên CPU, không dùng Ensemble):** Thiết kế 4 bậc đối chứng (`PP0 Raw`, `PP1 Threshold/Hysteresis`, `PP2 LCC + 3D Fill Holes` chọn khối chính theo $\sum p_i$, `PP3 Multifocal-Aware Anatomical CC + 3D Fill Holes` bảo toàn u đa ổ ~38,6% ca và cắt nhiễu xa trên MRI 2 vú), khóa tham số hoàn toàn trên `177` ca `validation`.
  - **Mục 5 (Giao thức chấm `Test` 300 ca):** Chấm 1 lần sau khi khóa cấu hình, đối chiếu `Raw vs Post-processed`, kiểm định cohort-stratified bootstrap `95% CI` + Wilcoxon signed-rank, và phân tích theo các trục có độ phủ thực tế cao (`Cohort`, `Size`, `Multifocal`, `Bilateral MRI / Scanner`, `Tumor Subtype`, `Age`; loại bỏ `breast_density` làm trục chính do khuyết `96,4%` trên bộ dữ liệu công khai).
  - **Mục 6 (Visualization):** Chuẩn hóa 6 nhóm hình báo cáo khoa học (lý giải vật lý `IP3`, sơ đồ pipeline, learning curves & delta bar Stage 1–3b, bản đồ sai số `TP/FP/FN` kèm failure case, minh họa 2D/3D Post-processing, và phân tích độ bền vững phân nhóm).
- **Phân công triển khai Giai đoạn 4 (`docs/phase4_delegation_tva_tvb.md` & đồng bộ Notebook ngày 12-12-2026):**
  - Đã tải lại `notebooks/FullVolume_Pipeline_Experiments.ipynb` bản mới nhất từ Google Drive (`50.9 KB`, `13 cells`, `7 cells` có output gồm trọn Stage 3b) ghi đè bản local.
  - Soạn hướng dẫn phân công chi tiết cho 2 thành viên **`TVA`** (tối ưu `evaluate` cho GPU 6–8 GB, `src/postprocessing/` thuần CPU `PP0..PP3`, `scripts/run_postprocessing.py`, `tests/test_postprocessing.py`, Phần A notebook `Phase4_PostProcessing_Test_Visualization.ipynb` chạy `val` → `PP_selected` → `test`) và **`TVB`** (`src/evaluation/statistics.py`, `scripts/run_statistical_analysis.py`, `src/visualization/` + `scripts/generate_figures.py` 6 nhóm hình 300 DPI, `tests/test_statistics_and_viz.py`, Phần B notebook), kèm đầy đủ link Google Drive tải/upload, hướng dẫn `venv` + CUDA theo card từng máy (ví dụ RTX 4050 6 GB) và quy trình fallback CPU nếu máy thành viên không có GPU.

---

## 3. Trạng thái Hạ tầng Local & Google Drive

### 3.1. Môi trường máy Local (Windows)
- Hệ điều hành: Windows (PowerShell 5.1), Python `3.12.10` trong `venv/`, PyTorch **`2.14.1+cu126`** trên `NVIDIA GeForce RTX 4050 Laptop GPU` (`bf16: true`).
- **Bản vá cục bộ trong `venv` (git-ignored, không sửa):** `venv/Lib/site-packages/_simpleitk_unicode_fix.py` & `.pth` dùng `os.path.relpath` khắc phục lỗi SimpleITK đọc đường dẫn chứa dấu tiếng Việt (`Năm 4...`). Lưu ý không chạy `pip install -r requirements.txt` bừa bãi để tránh ghi đè bản PyTorch CUDA trong `venv`.
- **Dữ liệu cục bộ (git-ignored):**
  - `data/processed/full_volume_v1/`: đầy đủ **1.480/1.480 `.npz` + `manifest.json`** (`83.26 GB`, `complete: True`, `errors: 0`).
  - `full_volume_v1.zip`: file nén `ZIP_STORED` ở thư mục gốc (`83.26 GB`).
  - Dữ liệu ảnh thô `.nii.gz` trong `data/raw/images/` và `segmentations/` đã được người dùng xóa ở local sau khi preprocess xong; vẫn giữ `clinical_and_imaging_info.xlsx`, `train_test_splits.csv` và `data/splits/splits_metadata.csv`.

### 3.2. Google Drive (`CS406-IPA/`)
- Thư mục Drive (`id: 1_R2FBnFZf3N0kXWirW1S9bpbid-Jt14M`) đã đồng bộ mã nguồn sau `4dd8aff` cùng 27 file cập nhật/sidecar, `full_volume_v1.zip` (`89.4 GB`), `mama_mia_raw.zip` (`94.3 GB`), `notebooks/FullVolume_Pipeline_Experiments.ipynb` (`id: 10RcA2nwNDB5Bed10XFS4naFvnm3JRuw3`) và [`notebooks/Phase4_PostProcessing_Test_Visualization.ipynb`](https://drive.google.com/file/d/1HWJa_6lkduLwswldYFYBf9b2bTH8ApX6/view) (`id: 1HWJa_6lkduLwswldYFYBf9b2bTH8ApX6`).
- Thư mục [`outputs/phase4a_tva_artifacts/` trên Drive](https://drive.google.com/drive/folders/1ppvfyfpJqhRN-mqKnlyBhkeQ7N_LGDIg) (`id: 1ppvfyfpJqhRN-mqKnlyBhkeQ7N_LGDIg`) lưu đầy đủ trọn bộ kết quả Phase 4A TVA: `phase4a_masks_all.zip` (`2.862` files `*_mask.nii.gz`, `42,80 MB`), cả `6` gói `M{1,2,3}_IP3_{val,test}_probs.zip` (`1.431` files `*_prob.nii.gz`, tổng `47,08 GiB`), `val_ablation.csv` và `postprocessing_config.json`.
- Thư mục [`outputs/baseline/` trên Drive](https://drive.google.com/drive/folders/1jXth04B02v67v7OBkjJ6z0TtqGPSv59e) (`id: 1jXth04B02v67v7OBkjJ6z0TtqGPSv59e`) hiện lưu đủ **13/13 checkpoint đã hoàn tất**:
  - **Stage 1–3 (8 runs):** `M1_IP1`, `M1_IP2`, `M1_IP3`, `M2_IP3`, `M3_IP3`, `M1_IP3_dual-add`, `M1_IP3_dual-gated`, `M1_IP3_boundary` cùng `selected_input.json` (`IP3`).
  - **Stage 3b (5/5 runs đã xong):** `M1_IP3_cse`, `M1_IP3_meta-concat`, `M1_IP3_meta-film`, `D0_context_control/M1_IP3`, `M1_IP3_global-context` (kết thúc lúc `02:33 GMT+7` ngày `09-12-2026`, `best_val_dice = 0.6298 @ ep30`, Early Stop Ep 55).
- **Compute Units (Colab Pro — NVIDIA L4):**
  - Giá GPU L4: `2.33 compute units/giờ` (Stage 1–3) → **`2.73 compute units/giờ`** (Stage 3b — 5 nhánh cải tiến mới).
  - Số dư hiện tại (sau khi hoàn tất đủ 13/13 runs ngày `09-12-2026`): **`156.93 compute units`** (từ `347.68` ban đầu; tổng đã dùng `190.75 units`).
- Kết quả định lượng chi tiết xem tại [`docs/stage1_3_experiment_results.md`](docs/stage1_3_experiment_results.md).
- **Quyết định chốt phạm vi (09-12-2026):** **Dừng hoàn toàn giai đoạn huấn luyện tại 13/13 runs (`patch_size = 96³`)** — không chạy thêm `ResEncUNet3D + Deep Supervision`, không chạy lại ở `128³`, không thêm pha `Post2`, không dùng Ensemble (đưa các hướng mở rộng vào phần Thảo luận & Hướng phát triển của báo cáo).
- **Bước tiếp theo:** Triển khai module `src/postprocessing/` (thuần CPU trên `*_prob.nii.gz`), chạy `evaluate --split val` để ablation chọn `PP_selected`, khóa `postprocessing_config.json`, chấm `evaluate --split test` (300 ca) đúng 1 lần cho 3 backbone (`M1_IP3`, `M2_IP3`, `M3_IP3`) song song `Raw vs + PP_selected`, và dựng bộ 6 hình Visualization.

## Cập nhật TVA Phase 4 — 13-12-2026

- Mã nguồn TVA Phase 4 được bàn giao trên nhánh `TVA_phase_4`, tách từ `main` tại commit `d3ff9f0`.
- Đã bổ sung PP0–PP3 tại src/postprocessing, CLI scripts/run_postprocessing.py, tests/test_postprocessing.py, phần A notebook Phase4_PostProcessing_Test_Visualization.ipynb và tùy chọn evaluate sw-batch-size, use-amp, chọn ghép GPU theo ngưỡng VRAM 10 GiB.
- tune-val đọc ba khóa validation, quét M2 và kiểm tra chéo M1, xuất outputs/postprocessing/val_ablation.csv và cấu hình khóa. Nếu không có cấu hình vượt PP0 theo các tiêu chí Dice, HD95 hữu hạn, số HD95 vô cực, FP, dự đoán rỗng và recall đa ổ trên cả M1/M2 thì chọn PP0. Mặc định dùng lưới hữu hạn, tùy chọn --grid nhận danh sách JSON trước khi khóa.
- apply kiểm tra hash split, clinical, ablation, khóa validation và tính nhất quán checkpoint/protocol trước khi ghi mask, metrics và evaluation lock. compare_experiments.py cho phép ghép val với val_postprocessed và test với test_postprocessed.
- PP3 dùng trung điểm trục x của trường nhìn RAS làm xấp xỉ mặt phẳng giữa theo metadata bilateral_mri. Giả định hình học này chưa được xác minh bằng ảnh thực tế và có thể lệch khi trường nhìn bất đối xứng.
- Test CPU ở môi trường tạm Python 3.13, PyTorch 2.13, MONAI 1.5.1, NumPy 2.5.3 đạt 96 passed với 105 cảnh báo thư viện. Smoke test improvements trên CPU thành công bằng dữ liệu tổng hợp. Môi trường tạm khác môi trường Python 3.12 và NumPy dưới 2 theo requirements, GPU chưa được kiểm tra trong lượt này.
- Workspace hiện không có data/processed/full_volume_v1/manifest.json hoặc outputs/baseline/M2_IP3/best.pt. Chưa chạy validation thực, chưa tạo ablation/cấu hình thực và chưa chạy test. Chờ dữ liệu và checkpoint để chạy validation, sau đó chờ trưởng nhóm chốt mô hình cuối cùng trước khi đánh giá test.

Ngày 13-12-2026 đã gỡ tích hợp Modal khỏi mã nguồn theo yêu cầu. Notebook Colab Phase 4 tiếp tục là điểm chạy validation của TVA.

### Bản vá hậu-audit TVA Phase 4 & Chuẩn bị chạy GPU Local (13-12-2026)
- **Môi trường & dữ liệu local đã sẵn sàng 100%:** Đã cài bổ sung `seaborn 0.13.2` vào `venv/` (cùng PyTorch `2.14.1+cu126`, RTX 4050 6 GB `bf16: True`); người dùng đã tải đủ `selected_input.json` và 3 bộ checkpoint `M1_IP3/best.pt`, `M2_IP3/best.pt`, `M3_IP3/best.pt` (+ `run_summary.json`) về `outputs/baseline/`, kết hợp 1.480 `.npz` có sẵn trong `data/processed/full_volume_v1/`.
- **4 bản vá & tối ưu đã áp dụng cho code TVA:**
  1. `scripts/run_postprocessing.py` (`is_ras_direction`): cho phép độ nghiêng gantry nhẹ trong hệ RAS (như `DUKE_001`: `-0.999, -1.0, 0.999` lệch `-0.037`) bằng ngưỡng chiếu trục chính `> 0.9` thay vì `np.allclose` tuyệt đối.
  2. `scripts/run_postprocessing.py` (`tune`, `--recall-tolerance`, mặc định `0.02`): thêm dung sai cho `multifocal_lesion_recall` khi lọc `eligible`, tránh tự quay nhầm về `PP0` nếu xóa hạt nhiễu rìa làm recall lệch vài phần nghìn; lưu `recall_tolerance` vào `postprocessing_config.json`.
  3. `src/evaluation/metrics.py`, `src/postprocessing/pipeline.py`, `scripts/run_postprocessing.py`: thay thế `distance_transform_edt` toàn thể tích trong `segmentation_metrics` và `PP3` bằng `scipy.spatial.cKDTree` trên bề mặt 6-lân cận + cache `prepare_truth_cache` dùng chung cho 18 cấu hình `tune-val` (đo thực tế trên `DUKE_001`: `2.83s` cho `prepare_truth_cache + PP0 + PP2 + PP3 + score`).
  4. `notebooks/Phase4_PostProcessing_Test_Visualization.ipynb`: khôi phục tiếng Việt UTF-8 sạch, tự nhận diện đường dẫn dự án local hoặc Colab Drive, hạ ngưỡng VRAM `>= 11.5 / 5.5 GiB` (để RTX 4050 `5.997 GiB` nhận đúng `SW_BATCH_M12=4`, `SW_BATCH_M3=2`), nâng cấp `run()` stream log real-time (`PYTHONUNBUFFERED=1`), kiểm tra đủ `selected_input.json` + `run_summary.json`, và thêm skip thông minh (`is_eval_done`) + bảng tóm tắt `Raw vs +PP_selected` trên `val`.
  5. `scripts/run_pipeline.py` (`manifest_matches_signature`): khắc phục lỗi cross-OS `ValueError: Checkpoint belongs to a different processed dataset` bằng cách đối chiếu lại SHA-256 `manifest.json` khi chỉ khác đường dẫn thô (`/content/drive/...` vs `D:\...`) mà toàn bộ `case_sha256`, `metadata_sha256` và cấu hình tiền xử lý trùng khớp tuyệt đối (`reconstructed SHA256 == bf527c58...`). Đã kiểm chứng `load_run` và `resolve_ip("selected")` thành công trên cả `M1_IP3`, `M2_IP3`, `M3_IP3` (`device=cuda`).
- **Kiểm thử sau sửa lỗi:** `.\venv\Scripts\python.exe -m pytest -q -rs --basetemp=.pytest_tmp` đạt **`99 passed in 43.87s`** (gồm `test_oblique_ras_direction_and_ckdtree_hd95_equivalence`, `test_tune_recall_tolerance_allows_minor_recall_dip` + kiểm tra lọc hạt bụi GT `< 50 mm³`, và `test_cross_os_manifest_signature_verification`).
- **Kết quả chạy thật `evaluate --split val` (GPU RTX 4050, `sw_overlap = 0.5`) & `tune-val` (CPU, `outputs/postprocessing/val_ablation.csv`):**
  - `M1_IP3` Raw (`PP0`): `Dice = 0.7107` (median `0.8244`), `HD95 = 65.96 mm`, `inf = 1`, `FP = 6.54/ca`.
  - `M2_IP3` Raw (`PP0`): `Dice = 0.7230` (median `0.8226`), `HD95 = 64.15 mm`, `inf = 1`, `FP = 7.35/ca`.
  - `M3_IP3` Raw (`PP0`): `Dice = 0.6818` (median `0.7989`), `HD95 = 75.65 mm`, `inf = 2`, `FP = 7.33/ca`.
  - **`PP_selected` đã khóa tại `outputs/postprocessing/postprocessing_config.json` (`config_id = 8`, `selection_rule = vs_pp2_multifocal`):** **`PP3` (`threshold=0.5, v_min=150, v_sec=150, alpha=0.05, peak=0.7, r_max=40`)** — thắng đồng thời trên cả `M1`, `M2`, và tổng quát hóa xuất sắc sang `M3` (không tham gia `tune-val`):
    - `M1_IP3 + PP3`: `Dice = 0.7130 (+0.23%)` (median **`0.8686`**, `+4.42%`), `HD95 = 27.43 mm (-58.4%)` (median **`4.90 mm`**, `-82.6%`), `inf = 1`, `FP = 0.25/ca` (`-96.2%`).
    - **`M2_IP3 + PP3` (Quán quân):** `Dice = 0.7340 (+1.10%)` (median **`0.8686`**, `+4.60%`), `HD95 = 23.66 mm (-63.1%)` (median **`4.24 mm`**, `-89.8%`), `inf = 1`, `FP = 0.28/ca` (`-96.2%`).
    - `M3_IP3 + PP3`: `Dice = 0.6906 (+0.88%)` (median **`0.8598`**, `+6.09%`), `HD95 = 27.77 mm (-63.3%)` (median **`4.58 mm`**, `-91.8%`), `inf = 2`, `FP = 0.32/ca` (`-95.6%`).
- **Kết quả chạy thật `evaluate --split test` Raw (300 ca, GPU RTX 4050, `sw_overlap = 0.5`, ngày 14-12-2026):**
  - `M1_IP3` Raw (`37.8p`): `Dice = 0.6990` (median `0.7614`), `HD95 = 91.67 mm` (median `72.18 mm`), `inf = 0`, `FP = 10.99/ca` (`DUKE: 0.5866`, `ISPY1: 0.7256`, `ISPY2: 0.7565`, `NACT: 0.7726`).
  - `M2_IP3` Raw (`34.0p`): `Dice = 0.6962` (median **`0.7847`**), `HD95 = 79.25 mm` (median **`52.21 mm`**), `inf = 0`, `FP = 9.90/ca` (`DUKE: 0.6122`, `ISPY1: 0.7320`, `ISPY2: 0.7376`, `NACT: 0.6887`).
  - `M3_IP3` Raw (`84.4p`): `Dice = 0.6547` (median `0.7448`), `HD95 = 94.28 mm` (median `79.10 mm`), `inf = 0`, `FP = 10.47/ca` (`DUKE: 0.5098`, `ISPY1: 0.7277`, `ISPY2: 0.7103`, `NACT: 0.7436`).
- **Kết quả chạy thật `apply --split test` với `PP3 (id=8)` (300 ca, CPU, tổng `22.5p`, ngày 14-12-2026 — HOÀN TẤT 100% PHẦN TVA):**
  - **`M1_IP3 + PP3`** (`7.6p`): `Dice = 0.7206 (+2.16%)` (median **`0.8435`**, `+8.21%`), `HD95 = 23.23 mm (-74.7%)` (median **`5.43 mm`**, `-92.5%`, `p95 = 147.86`), `inf = 0`, `FP = 0.20/ca (-98.2%)` (`DUKE: 0.6085 / 44.46 mm`, `ISPY1: 0.7387 / 14.03 mm`, `ISPY2: 0.7843 / 14.38 mm`, `NACT: 0.7732 / 9.80 mm`).
  - **`M2_IP3 + PP3`** (`8.3p`): `Dice = 0.7160 (+1.98%)` (median **`0.8417`**, `+5.70%`), **`HD95 = 22.21 mm (-72.0%)`** (median **`5.79 mm`**, `-88.9%`, **`p95 = 118.65`**), `inf = 0`, `FP = 0.21/ca (-97.9%)` (**`DUKE: 0.6264 / 37.27 mm`**, `ISPY1: 0.7402 / 14.80 mm`, `ISPY2: 0.7712 / 15.70 mm`, `NACT: 0.6658 / 19.47 mm`).
  - **`M3_IP3 + PP3`** (`6.6p`): `Dice = 0.6685 (+1.38%)` (median **`0.8132`**, `+6.84%`), `HD95 = 30.83 mm (-67.3%)` (median **`7.41 mm`**, `-90.6%`, `p95 = 157.72`), `inf = 0`, `FP = 0.25/ca (-97.6%)` (`DUKE: 0.5214 / 57.28 mm`, `ISPY1: 0.7442 / 13.03 mm`, `ISPY2: 0.7232 / 23.18 mm`, `NACT: 0.7683 / 11.69 mm`).
- **Báo cáo, Lưu trữ & Chuyển tiếp (14-12-2026):**
  - Đã hoàn tất báo cáo đầy đủ Phase 4A TVA tại [`docs/phase4a_tva_execution_report.md`](docs/phase4a_tva_execution_report.md) kèm bảng kết quả `val`/`test`, các bản vá hậu-audit (`99 passed`), danh sách **63 file `.csv`/`.json` (`341.1 KB`)** mở ngoại lệ `.gitignore` theo dõi trên GitHub và đầy đủ liên kết Google Drive [`phase4a_tva_artifacts/`](https://drive.google.com/drive/folders/1ppvfyfpJqhRN-mqKnlyBhkeQ7N_LGDIg).
  - **Trạng thái hiện tại:** Đã hoàn tất 100% phạm vi **`TVA`** và dừng tại đây; phần **`TVB`** (kiểm định thống kê Bootstrap + Wilcoxon, bảng phân nhóm lâm sàng và bộ 6 hình Visualization 300 DPI) chưa đụng tới.

---

## 7. Giai đoạn 4 — Phần `TVB` (thống kê & visualization, 15-12-2026)

- **Nhánh:** `TVB`, dựa trên `main` `de61682` (gồm kết quả `TVA`); đã commit, push và merge vào `main` theo yêu cầu người dùng.
- **File mới:** `src/evaluation/statistics.py`, `scripts/run_statistical_analysis.py`, `src/visualization/{__init__,figures,render3d}.py`, `scripts/generate_figures.py`, `tests/test_statistics_and_viz.py`, `docs/phase4_tvb_run_guide.md`. Kết quả (`outputs/analysis/`, `outputs/figures/`) không đưa vào Git, lưu trên Drive `CS406-IPA/outputs/` (đã upload `figures/` 6 file và `analysis/` 9 file, đã đối chiếu tên file). Notebook Phase 4 được nối thêm Phần B vào sau các cell của `TVA`; `requirements.txt` thêm `matplotlib`, `scikit-image`.
- **Hình 5** dùng `src.postprocessing.postprocess` với cấu hình đã khóa (bỏ bản cài tham chiếu trước đó).
- **Kiểm thử (CPU, `.venv`):** `pytest` `109 passed`; Phần B của notebook chạy hết trên số thật.
- **Kết quả thật:** đủ bảng `val`/`test`, kiểm định ghép cặp và cả 6 hình. Đã lấy riêng từ zip trên Drive (không tải cả 83 GB): 8 `.npz`, 2 `_prob.nii.gz`, 12 mask; Dice/HD95 tính lại khớp `metrics.csv` của `TVA` (16/16). Các file này nằm ở `data/processed/full_volume_v1/` và `outputs/baseline/` (git-ignored).
- **Hình 5:** đã đổi dòng đa ổ sang `ISPY2_934906` theo yêu cầu người dùng (`PP2` 0,748, `PP3` 0,942); đây là ca minh họa, chỉ 2/65 ca đa ổ `val` có PP3 giữ được từ hai cụm trúng khối u.
- **Phát hiện cần thảo luận:** sau `PP3`, số ca test `Dice = 0` tăng (`M1` 2→30, `M2` 5→27, `M3` 3→42). Trên `test`, chênh Dice `M1+PP` so với `M2+PP` không có ý nghĩa (Wilcoxon p=0,72).

---

## 8. Tổng hợp nội dung phục vụ Slide thuyết trình & Bổ sung phân tích (16-12-2026)

- **Chấm bổ sung `evaluate --split val` (`sw_overlap=0.5`, RTX 4050 6 GB) cho Stage 1 (`M1_IP1`, `M1_IP2`):**
  - Tải `M1_IP1` và `M1_IP2` từ Drive; chạy xong mỗi mô hình ~13.2 phút, xóa `*_prob.nii.gz` sau khi lưu `metrics*.csv` để giữ dung lượng đĩa gọn.
  - Kết quả đồng bộ 3 cấu hình đầu vào trên `Val` (`177` ca, `sw_overlap=0.5`):
    - `M1_IP1` (`Z(Post1)`): `Mean Dice = 0.6254` (median `0.6911`), `Mean HD95 = 88.99 mm` (median `76.13 mm`), `FP = 21.41/ca`, `inf = 0`.
    - `M1_IP2` (`Z(Post1) − Z(Pre)`): `Mean Dice = 0.6982` (median `0.7856`), `Mean HD95 = 74.52 mm` (median `52.40 mm`), `FP = 7.47/ca`, `inf = 0`.
    - `M1_IP3` (`[Post1, Post1 − Pre]`): `Mean Dice = 0.7107` (median `0.8244`), `Mean HD95 = 65.96 mm` (median `28.23 mm`), `FP = 6.54/ca`, `inf = 1`.
- **Kiểm định giả định hình học mặt phẳng giữa (`x_mid`) của `PP3` (`scripts/analyze_midline_geometry.py`):**
  - Lưu kết quả tại `outputs/analysis/midline_geometry_audit.csv` và `.json` cho toàn bộ **181 ca `bilateral_mri`** (`43 val + 138 test`).
  - Độ lệch trung tâm cơ thể (`Otsu centroid` trên `Post1`) so với `x_mid = (W-1)/2`: mean **`8.18 mm`**, median **`7.09 mm`**, p95 **`20.36 mm`**, max **`33.42 mm`**. Có **`0/181` ca** có tổn thương thật ($\ge 50\text{ mm}^3$) ở hai bên `x_mid`, và chỉ `1/181` ca (`ISPY2_706169` ở `val`) có GT cắt qua `x_mid`.
- **Biểu đồ phân tích lỗi mới (`scripts/generate_error_analysis_charts.py`, 300 DPI):**
  - `outputs/figures/fig7_pp3_scatter_raw_vs_pp3.png`: Scatter `Raw Dice vs +PP3 Dice` trên 300 ca `Test` (`M2` và `M1`).
  - `outputs/figures/fig8_dice0_failure_breakdown.png`: Bar chart gia tăng ca `Dice = 0` (`M1/M2/M3`) và phân rã `27` ca `Dice = 0` của `M2+PP3` (`DUKE: 19/27`, `Bilateral: 21/27`, `Small: 17/27`).
- **Cập nhật [`docs/presentation_slide_content.md`](docs/presentation_slide_content.md):** Điều chỉnh phục vụ chung cho 2 môn (*Xử lý ảnh và ứng dụng* & *Nhập môn Thị giác máy tính*), loại bỏ hoàn toàn 7 biến thể cải tiến (Stage 3/3b) và kiểm định thống kê (Bootstrap/Wilcoxon), tích hợp bảng Stage 1 `HD95/FP`, kiểm định `x_mid` và 2 biểu đồ `fig7`, `fig8` vào lộ trình 17 slides. Không sửa mã nguồn huấn luyện hay chạy lại `test`.
- **Đóng gói thư mục [`presentation/`](presentation/) & đồng bộ nhánh Git mới (`presentation-slides`):**
  - Gom toàn bộ tài nguyên nhẹ phục vụ slide vào `presentation/` gồm [`presentation/README.md`](presentation/README.md), [`presentation/presentation_slide_content.md`](presentation/presentation_slide_content.md), `presentation/figures/` (`8` hình PNG 300 DPI gồm `fig1`, `fig2`, `fig3_learning_curves_stage1_2` mới dựng, `fig4`–`fig8`) và `presentation/tables/` (`10` tệp CSV/JSON).
  - Đẩy các tệp nặng/mới lên Google Drive `CS406-IPA/`: tạo thư mục `presentation/` (`1QFk6RuRM8IxkQFLCQBFIs-VpIGsO9T8G`) chứa `stage1_m1_ip1_ip2_val_masks.zip` (`17Wk8a56Qwx5k9zK0GzyIvH_ilvb3gJEH`), tải bổ sung `fig3_learning_curves_stage1_2.png` (`1V9-a_5Cg_2gqrY7Vr3IvYKdHcLl2ahD7`), `fig7` (`1WFI4B0g8veN-8nXSw0moWVX_IjLP95_h`), `fig8` (`1iGlIc-ceGB494rmip_3A1g3p4Kkk-BFJ`) vào `outputs/figures/` và `midline_geometry_audit.{csv,json}`, `stage1_val_input_comparison.csv` vào `outputs/analysis/`.
  - Tạo nhánh mới `presentation-slides` theo yêu cầu người dùng và đẩy toàn bộ thay đổi lên `origin/presentation-slides`.
