# SCB-TumorSeg

Đồ án phân đoạn khối u vú 3D từ ảnh DCE-MRI của bộ dữ liệu MAMA-MIA. Dự án hỗ trợ ba cấu hình đầu vào (`IP1`, `IP2`, `IP3`), ba backbone (`M1`, `M2`, `M3`) và 7 nhánh biến thể trên `M1 + IP3` (`dual-add`, `dual-gated`, `boundary`, `cse`, `global-context`, `meta-concat`, `meta-film`).

Chi tiết phương pháp nằm trong [đặc tả pipeline](docs/scb_tumorseg_image_preprocessing_plan.md). Kết quả thực nghiệm Giai đoạn 1–3b được tổng hợp tại [báo cáo kết quả](docs/stage1_3_experiment_results.md) và nhật ký trạng thái kỹ thuật tại [PROJECT_STATE.md](PROJECT_STATE.md).

## Cài đặt

Sử dụng Python 3.10–3.12 và cài các thư viện cần thiết.

~~~bash
python -m pip install -r requirements.txt
~~~

Chạy các lệnh từ thư mục gốc repo. Chương trình tự chọn thiết bị tính toán có sẵn. Có thể thêm --device cpu hoặc --device cuda vào lệnh train, evaluate, infer và smoke-test để chỉ định thiết bị.

## Chuẩn bị dữ liệu

Đặt ảnh và expert mask theo cấu trúc sau.

~~~text
data/raw/images/<CASE_ID>/<CASE_ID>_0000.nii.gz
data/raw/images/<CASE_ID>/<CASE_ID>_0001.nii.gz
data/raw/images/<CASE_ID>/<CASE_ID>_0002.nii.gz
...
data/raw/segmentations/expert/<CASE_ID>.nii.gz
data/splits/splits_metadata.csv
~~~

Pre tương ứng _0000, Post1 tương ứng _0001. Các pha sau của cùng ca được dùng để tính thống kê chuẩn hóa chung. File pha có thể đặt trực tiếp trong raw_images_dir hoặc trong thư mục từng ca. Tên ca hỗ trợ chữ hoa và chữ thường.

Chỉnh đường dẫn trong [configs/default_config.yaml](configs/default_config.yaml). Các đường dẫn tương đối được tính từ thư mục gốc repo. Split mặc định gồm 1.003 ca train, 177 ca validation và 300 ca test.

## Tiền xử lý

~~~bash
python scripts/run_pipeline.py preprocess
~~~

Pipeline đưa ảnh về hướng RAS và lưới Post1 đẳng hướng 1 mm, chuẩn hóa bằng mean/std chung của các pha và tạo hai kênh Post1, Post1 − Pre có giữ dấu. Expert mask được nội suy nearest-neighbor trên cùng lưới.

Kết quả lưu tại data/processed/full_volume_v1. Mỗi file NPZ chứa ảnh toàn trường nhìn, mask, thông tin hình học và thống kê chuẩn hóa. manifest.json ghi trạng thái các ca và SHA-256 từng file. Chạy lại cùng lệnh để dùng lại file hợp lệ và xử lý các ca thất bại.

Có thể tạo lại split từ bảng clinical và split chính thức bằng lệnh sau.

~~~bash
python scripts/run_pipeline.py preprocess --rebuild-splits
~~~

## Huấn luyện baseline

### So sánh cấu hình đầu vào trên M1

| Cấu hình | Đầu vào |
| --- | --- |
| IP1 | Z(Post1), một kênh |
| IP2 | Z(Post1) − Z(Pre), một kênh |
| IP3 | Ghép [IP1, IP2], hai kênh |

~~~bash
python scripts/run_pipeline.py train --model M1 --ip IP1
python scripts/run_pipeline.py train --model M1 --ip IP2
python scripts/run_pipeline.py train --model M1 --ip IP3
python scripts/run_pipeline.py select-input
~~~

Mỗi run giữ cùng cấu hình đầu vào từ train đến validation/test. select-input chọn cấu hình có best validation Dice cao nhất sau khi cả ba run hoàn tất. Kết quả lưu trong outputs/baseline/selected_input.json. Khi bằng điểm, thứ tự ưu tiên là IP1, IP2 rồi IP3.

### So sánh backbone

| Model | Kiến trúc |
| --- | --- |
| M1 | PlainConvUNet sáu tầng từ thư viện dùng trong nnU-Net v2 |
| M2 | Attention U-Net 3D |
| M3 | Swin UNETR |

Dùng đầu vào đã chọn để huấn luyện M2 và M3. Run M1 tương ứng được dùng lại từ bước trước.

~~~bash
python scripts/run_pipeline.py train --model M2 --ip selected
python scripts/run_pipeline.py train --model M3 --ip selected
~~~

Ba backbone dùng trainer chung với AdamW, warmup/cosine và Dice+BCE. Train lấy patch 3D, validation quét toàn ảnh bằng sliding window. best.pt được chọn theo validation Dice. Chạy lại lệnh train tương ứng để resume.

## Huấn luyện các biến thể M1

Các thí nghiệm dùng M1 + IP3 baseline làm đối chứng.

| --variant | Cấu trúc |
| --- | --- |
| baseline | Ghép hai kênh tại đầu vào, một encoder |
| dual-add | Hai encoder độc lập cho Post1 và subtraction, cộng feature maps cùng mức |
| dual-gated | Hai encoder, hợp nhất feature maps bằng trọng số theo vị trí |
| boundary | Đầu phân đoạn chính và đầu phụ dự đoán biên sau decoder cuối |

~~~bash
python scripts/run_pipeline.py train --model M1 --ip IP3 --variant dual-add
python scripts/run_pipeline.py train --model M1 --ip IP3 --variant dual-gated
python scripts/run_pipeline.py train --model M1 --ip IP3 --variant boundary --boundary-weight 0.2 --boundary-radius 1
~~~

Với boundary, nhãn biên được tạo từ expert mask toàn ảnh trước khi crop và được biến đổi đồng bộ với ảnh. Loss train gồm Dice+BCE cho mask và loss biên có trọng số mặc định 0.2. Radius mặc định là 1 voxel. Đầu phụ được dùng trong train, còn evaluate/infer trả đầu phân đoạn chính.

Mỗi biến thể lưu trong một thư mục riêng, ví dụ M1_IP3_dual-add hoặc M1_IP3_boundary. Variant và tham số loss biên được lưu trong checkpoint.

## Đánh giá

Đánh giá ba backbone với đầu vào đã chọn.

~~~bash
python scripts/run_pipeline.py evaluate --model M1 --ip selected --split test
python scripts/run_pipeline.py evaluate --model M2 --ip selected --split test
python scripts/run_pipeline.py evaluate --model M3 --ip selected --split test
~~~

Đánh giá các cải tiến và baseline đối chứng trên cùng IP3.

~~~bash
python scripts/run_pipeline.py evaluate --model M1 --ip IP3 --variant baseline --split test
python scripts/run_pipeline.py evaluate --model M1 --ip IP3 --variant dual-add --split test
python scripts/run_pipeline.py evaluate --model M1 --ip IP3 --variant dual-gated --split test
python scripts/run_pipeline.py evaluate --model M1 --ip IP3 --variant boundary --split test
~~~

Chọn cấu hình bằng validation trước khi chấm test. Test yêu cầu run đã hoàn tất. Kiến trúc, patch, overlap và ngưỡng được đọc từ checkpoint. Có thể thay --split test bằng --split val để chấm validation.

Kết quả nằm trong outputs/baseline/<MODEL>_<IP>[_<VARIANT>]/<SPLIT>.

| File | Nội dung |
| --- | --- |
| <CASE_ID>_prob.nii.gz | Bản đồ xác suất u toàn trường nhìn Post1 |
| <CASE_ID>_mask.nii.gz | Mask nhị phân thô trên lưới 1 mm |
| metrics.csv | Dice và HD95 từng ca |
| metrics_by_cohort.csv | Trung bình theo cohort và số ca |
| evaluation_config.json | Hash checkpoint và cấu hình đánh giá |

Probability và mask giữ spacing/origin/direction của lưới Post1 sau resample. HD95 được tính theo mm. Khi cả hai mask rỗng, Dice=1 và HD95=0. Khi chỉ một mask rỗng, Dice=0 và HD95=inf.

## Suy luận một ca

~~~bash
python scripts/run_pipeline.py infer --model M1 --ip selected --case data/processed/full_volume_v1/DUKE_001.npz --output outputs/baseline/predict_DUKE_001
~~~

Đối với một biến thể đã train, truyền thêm --variant tương ứng.

~~~bash
python scripts/run_pipeline.py infer --model M1 --ip IP3 --variant boundary --case data/processed/full_volume_v1/DUKE_001.npz --output outputs/baseline/predict_boundary_DUKE_001
~~~

File của ca mới có thể được tạo bằng preprocess_case với expert_path=None rồi save_case. Khi dùng riêng một run đã train, chỉ rõ IP1, IP2 hoặc IP3 theo checkpoint.

## Cấu hình

Patch size, batch size, số epoch, cách lấy patch và overlap được cấu hình trong configs/default_config.yaml. Batch đưa vào model có batch_size × patches_per_case patch.

Có thể dùng một file YAML riêng bằng --config trước tên lệnh.

~~~bash
python scripts/run_pipeline.py --config configs/default_config.yaml train --model M1 --ip IP1
~~~

Resume yêu cầu cấu hình khớp checkpoint. Đặt outputs_dir mới khi chạy một bộ cấu hình khác.

## Kết quả thực nghiệm (Giai đoạn 1–3b) & Kho Checkpoint

Toàn bộ checkpoint (`best.pt`, `last.pt`), `history.csv` và `run_summary.json` của 13 runs trên Google Colab Pro (NVIDIA L4) được lưu tại **[Google Drive — outputs/baseline (13 runs)](https://drive.google.com/drive/folders/1jXth04B02v67v7OBkjJ6z0TtqGPSv59e)**.

| Giai đoạn | Run | Best Val Dice | Best Epoch | Last Epoch | Ghi chú |
| --- | --- | :---: | :---: | :---: | --- |
| Stage 1 (Input) | `M1_IP1` | `0.5907` | 120 | 120/120 | `Z(Post1)` |
| Stage 1 (Input) | `M1_IP2` | `0.6763` | 65 | 90/120 *(ES)* | `Z(Post1) − Z(Pre)` |
| Stage 1 (Input) | `M1_IP3` | `0.7003` | 100 | 120/120 | `[Post1, Post1 − Pre]` *(được `select-input` chọn)* |
| **Stage 2 (Backbone)** | **`M2_IP3`** | **`0.7152`** | **90** | **115/120 *(ES)*** | **Quán quân toàn dự án (`AttentionUNet3D`, 16.7M)** |
| Stage 2 (Backbone) | `M3_IP3` | `0.6730` | 50 | 75/120 *(ES)* | `SwinUNETR3D` (62.2M) |
| Stage 3 (M1 + IP3) | `M1_IP3_dual-add` | `0.6966` | 110 | 120/120 | 2 encoder cộng feature maps |
| Stage 3 (M1 + IP3) | `M1_IP3_boundary` | `0.6899` | 120 | 120/120 | Đầu phụ học dải biên |
| Stage 3 (M1 + IP3) | `M1_IP3_dual-gated` | `0.6730` | 95 | 120/120 | 2 encoder + cổng không gian |
| Stage 3b (Control) | `D0_context_control/M1_IP3` | `0.7045` | 95 | 120/120 | Baseline `M1_IP3` với mode `case_before_crop` |
| Stage 3b (M1 + IP3) | `M1_IP3_cse` | `0.6975` | 75 | 100/120 *(ES)* | Channel/Spatial Squeeze-Excite |
| Stage 3b (M1 + IP3) | `M1_IP3_meta-concat` | `0.6909` | 70 | 95/120 *(ES)* | Ghép timing metadata ở bottleneck |
| Stage 3b (M1 + IP3) | `M1_IP3_meta-film` | `0.6476` | 50 | 75/120 *(ES)* | Điều biến FiLM theo timing metadata |
| Stage 3b (M1 + IP3) | `M1_IP3_global-context` | `0.6298` | 30 | 55/120 *(ES)* | Global context 3D (`case_before_crop`) |

Toàn bộ 7/7 biến thể cải tiến trên `M1 + IP3` đều chưa vượt qua baseline `M1_IP3` (`0.7003`) hay `M2_IP3` (`0.7152`); xem phân tích chi tiết tại [docs/stage1_3_experiment_results.md](docs/stage1_3_experiment_results.md).

## Kiểm thử

~~~bash
python -m pytest -q -rs
python scripts/run_pipeline.py smoke-test
python scripts/run_pipeline.py smoke-test --improvements
~~~

smoke-test tạo NIfTI tổng hợp để kiểm tra tiền xử lý, train, validation toàn ảnh và xuất/đọc lại mask. Cờ --improvements kiểm tra thêm các biến thể hai encoder và đầu biên.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
| --- | --- |
| configs/ | Cấu hình dữ liệu và huấn luyện |
| scripts/run_pipeline.py | Các lệnh preprocess, train, select-input, evaluate, infer và smoke-test |
| src/preprocessing/ | Chia tập và tiền xử lý toàn ảnh |
| src/datasets/ | Đọc dữ liệu, tạo nhãn biên và lấy patch train |
| src/models/ | Các backbone và biến thể M1 |
| src/engine/ | Huấn luyện, checkpoint và sliding-window inference |
| src/evaluation/ | Chỉ số đánh giá |
| tests/ | Kiểm thử baseline và các cải tiến |
| notebooks/ | `FullVolume_Pipeline_Experiments.ipynb` (Colab Pro L4, Stage 1–3b) và `five_branches_colab.ipynb` |
| docs/ | Đặc tả phương pháp và [báo cáo kết quả Stage 1–3b](docs/stage1_3_experiment_results.md) |
| PROJECT_STATE.md | Nhật ký trạng thái mã nguồn, tối ưu phần cứng, Drive và compute units |
| AGENTS.md | Quy ước vận hành cho AI Agent trong repo |
| legacy/ | Mã nguồn và tài liệu của các vòng thực nghiệm trước |
| MAMA-MIA/ | Mã nguồn tham khảo của bộ dữ liệu |

## Năm nhánh cải tiến

Notebook `notebooks/five_branches_colab.ipynb` mount Drive, cài môi trường Python 3.12, chạy kiểm thử và gọi huấn luyện, đánh giá, suy luận. Ngoài ra, [notebooks/FullVolume_Pipeline_Experiments.ipynb](notebooks/FullVolume_Pipeline_Experiments.ipynb) (Cell 7b) chạy trọn 5 nhánh (`cse`, `meta-concat`, `meta-film`, `D0`, `global-context`) với bộ cờ tối ưu RAM/VRAM cho Colab Pro L4 (`--outputs-dir`, `--spatial-transform-mode`). Sửa `PROJECT` và các đường dẫn dữ liệu cho phù hợp với Drive.

Các cấu hình A0–E2 nằm trong `configs/experiments/`. D0 (`context_control`) là đối chứng cho D1 (`global_context`). Mỗi seed và cấu hình cần thư mục `outputs_dir` riêng. Bộ dữ liệu phải theo hợp đồng `full_volume_v1` của pipeline main và có manifest hoàn chỉnh. Bộ NPZ 96³ legacy cần được xử lý theo pipeline full-volume trước khi sử dụng.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/run_pipeline.py smoke-test --improvements --device cpu
python scripts/prepare_conditioning_metadata.py --config configs/experiments/meta_film_timing.yaml
python scripts/run_pipeline.py --config configs/experiments/cse.yaml train --model M1 --ip IP3 --variant cse
python scripts/run_pipeline.py --config configs/experiments/global_context.yaml train --model M1 --ip IP3 --variant global-context
python scripts/run_pipeline.py --config configs/experiments/meta_film_timing.yaml train --model M1 --ip IP3 --variant meta-film
python scripts/run_pipeline.py --config configs/experiments/meta_film_timing.yaml evaluate --model M1 --ip IP3 --variant meta-film --split val
```

Đánh giá metadata hỗ trợ `--timing-diagnostics` cho 20 phép xáo timing theo cohort và điều kiện missing. Dual-gated hỗ trợ `--gate-diagnostics`. Kết quả và cấu hình được khóa trong thư mục run. Dùng `python scripts/compare_experiments.py --pair CONTROL/val CANDIDATE/val --output OUTPUT` để tính delta Dice ghép cặp và bootstrap theo cohort, lặp lại `--pair` cho các seed tương ứng. Với D1, chọn D0 làm control.
