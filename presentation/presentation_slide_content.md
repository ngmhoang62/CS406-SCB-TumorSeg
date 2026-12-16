# Nội dung Toàn diện cho Slide Thuyết trình Đồ án (`SCB-TumorSeg`)

> **Mục đích tài liệu:** Cung cấp toàn bộ nội dung học thuật, công thức toán học, sơ đồ quy trình, thiết lập thực nghiệm, bảng số liệu chuẩn xác, phân tích lỗi kèm biểu đồ, kịch bản Demo và tài liệu tham khảo để soạn slide thuyết trình dùng chung cho **2 môn học**:
> 1. **Xử lý ảnh và ứng dụng (`CS406`)** — nhấn mạnh tiền xử lý ảnh y khoa 3D, chuẩn hóa không gian/cường độ và thuật toán hậu xử lý hình thái giải phẫu.
> 2. **Nhập môn Thị giác máy tính** — nhấn mạnh phát biểu bài toán 3D Semantic Segmentation, đối chứng 3 họ kiến trúc (`CNN`, `Attention CNN`, `3D Vision Transformer`) và phân tích hành vi mô hình.
>
> **Nguồn đối chứng số liệu:** Toàn bộ số liệu được trích xuất từ thực nghiệm thật trên dữ liệu MAMA-MIA (`1.480` ca): `outputs/baseline/M1_IP{1,2,3}/val/`, `outputs/baseline/M{1,2,3}_IP3/{val,val_postprocessed,test,test_postprocessed}/`, `outputs/postprocessing/{val_ablation.csv, postprocessing_config.json}`, `outputs/analysis/midline_geometry_audit.json`, `data/splits/splits_metadata.csv`, và bộ hình báo cáo tại `outputs/figures/` (cùng Google Drive `CS406-IPA/outputs/`).

---

## Phần 0: Góp ý Phản biện & Chỉnh sửa Cấu trúc Slide (Editorial Audit)

Trước khi dàn trang slide, cần chỉnh sửa các điểm sai kỹ thuật trong dàn ý ban đầu và lưu ý cách điều chỉnh trọng tâm cho từng môn:

### 0.1. Các sai sót kỹ thuật trong dàn ý gốc cần sửa ngay

| Nội dung trong dàn ý gốc | Sai sót kỹ thuật | Chỉnh sửa chuẩn xác |
| :--- | :--- | :--- |
| *"Pre-processing... ra 3 kênh ảnh nào"* và *"từ 3 kênh ảnh đưa vào 3 mô hình"* | Nhầm giữa **cấu hình đầu vào** và **số kênh ảnh**. | Tiền xử lý tạo **2 kênh ảnh cơ sở**: $C_1 = Z(\text{Post1})$ và $C_2 = Z(\text{Post1}) - Z(\text{Pre})$. Từ đó lập thành **3 cấu hình đầu vào** để thử trên `M1`: `IP1` (**1 kênh** $[C_1]$), `IP2` (**1 kênh** $[C_2]$), `IP3` (**2 kênh** $[C_1, C_2]$). Đầu vào chính thức đưa vào `M1, M2, M3` là **`IP3` (2 kênh)**, không phải 3 kênh. |
| *"3 mô hình nnUNet, AttentionUNet, SwinUNet"* | `SwinUNet` là tên mạng 2D (Cao et al., 2022). | Mô hình `M3` trong dự án là **`Swin UNETR 3D`** (`feature_size=48`, `62.2M` params), xử lý trực tiếp thể tích 3D. Bộ 3 chuẩn xác: **`M1`: nnU-Net v2 3D (`PlainConvUNet`)**, **`M2`: Attention U-Net 3D**, **`M3`: Swin UNETR 3D**. |
| *"đầu ra sau modeling là sẽ đưa vào 2 kênh, một là PP0 và PP cải thiện cao nhất"* | Diễn đạt dễ gây hiểu nhầm Modeling xuất ra 2 kênh mask. | Modeling xuất ra **1 bản đồ xác suất 3D liên tục** $\hat{\mathbf{P}} \in [0, 1]^{D \times H \times W}$ (qua Sliding-Window Gaussian Blending + Sigmoid). Sau đó, từ $\hat{\mathbf{P}}$ mới đưa vào **2 nhánh hậu xử lý song song** để so sánh: **`PP0` (Raw: $\hat{P} \ge 0.5$)** và **`PP3` (Multifocal-Aware Anatomical CC + 3D Fill Holes)** $\to$ ra mặt nạ nhị phân $\hat{\mathbf{Y}} \in \{0, 1\}^{D \times H \times W}$. |

### 0.2. Gợi ý Tên Đề Tài (Dùng chung cho cả 2 môn)

| Phương án | Tên đề tài gợi ý | Ghi chú |
| :--- | :--- | :--- |
| **PA1 (Khuyên dùng)** | **Phân đoạn Khối u Vú 3D trên Ảnh DCE-MRI Toàn Trường Nhìn: Đánh giá Biểu diễn Động học, Kiến trúc Mạng và Hậu xử lý Hình thái Giải phẫu** | Bao quát trọn vẹn cả phần *Xử lý ảnh* (tiền xử lý + hình thái 3D) lẫn *Thị giác máy tính* (deep learning 3D). |
| **PA2** | **SCB-TumorSeg: Hệ thống Phân đoạn U Vú 3D Đa Trung tâm trên Ảnh DCE-MRI kết hợp Tiền xử lý Chuẩn hóa Pha và Hậu xử lý Bảo toàn Đa Ổ** | Ngắn gọn, nhấn mạnh tên hệ thống và tính ứng dụng. |
| **PA3** | **Đối chứng các Kiến trúc Học sâu 3D và Kỹ thuật Xử lý Ảnh Tiền/Hậu kỳ cho Bài toán Phân đoạn U Vú trên Bộ Dữ liệu MAMA-MIA** | Phù hợp nếu muốn nhấn mạnh tính chất thực nghiệm đối chứng. |

### 0.3. Điều chỉnh trọng tâm khi thuyết trình ở mỗi môn
- **Khi trình bày cho môn *Xử lý ảnh và ứng dụng (`CS406`)*:** Dành nhiều thời lượng hơn cho **Slide 5** (cơ sở vật lý của tái lấy mẫu `1 mm`, Z-score chung giữa các pha, ảnh hiệu giữ dấu `Post1 − Pre` giảm `65.1%` cụm FP ngay ở đầu vào), **Slide 7** (thuật toán hậu xử lý `PP3`: liên thông 26-lân cận, tiêu chí tổng xác suất tích lũy, khoảng cách bề mặt `cKDTree`, lấp lỗ 3D, kiểm định mặt phẳng giữa `x_mid`), và **Slide 14–15** (phân tích ca cứu nhiễu xa & ca lỗi mất u nhỏ).
- **Khi trình bày cho môn *Nhập môn Thị giác máy tính*:** Dành nhiều thời lượng hơn cho **Slide 3** (phát biểu bài toán 3D Semantic Segmentation), **Slide 6** (cơ chế học đặc trưng của `CNN 6 tầng` vs `Attention Gate` vs `3D Shifted-Window Self-Attention`, hàm loss `Dice + BCE`, `Sliding-Window Gaussian`), **Slide 11–13** (so sánh `M1/M2/M3` trên `Test` và lý do `Swin UNETR 3D` kém hiệu quả hơn CNN khi train từ đầu trên `1.003` ca).

### 0.4. Kiểm soát phạm vi bằng chứng thực nghiệm (Giữ / Bỏ)
- **Đã loại bỏ khỏi bộ slide chính:** Toàn bộ nội dung tối ưu phần mềm/hạ tầng (`float16` cache, `cKDTree` speed-up, cross-OS manifest fix, Colab compute units, unit tests), biến `breast_density` (khuyết `96,4%`), các biến thể kiến trúc ngoài phạm vi (`Stage 3/3b`) và các phép kiểm định giả thuyết thống kê (chỉ báo cáo số liệu thực nghiệm trực tiếp).
- **Lưu ý về hình `fig3_learning_curves_stage1_2.png`:** Đã dựng mới bản 2 panel sạch (Panel A: Stage 1 `IP1/IP2/IP3` trên `M1`, Panel B: Stage 2 `M1/M2/M3` trên `IP3`), loại bỏ hoàn toàn Panel C chứa 7 biến thể ngoài phạm vi.
- **Số liệu bổ sung vừa hoàn tất:**
  1. Đã chạy xong `evaluate --split val` (`sw_overlap=0.5`) trên RTX 4050 6 GB cho `M1_IP1` và `M1_IP2`, giúp bảng Stage 1 có đầy đủ **`Dice`, `HD95`, `FP/ca`** đồng bộ với Stage 2 và Stage 4.
  2. Đã chạy **kiểm định hình học mặt phẳng giữa (`x_mid`)** của `PP3` trên toàn bộ **181 ca `bilateral_mri`** (`43 val + 138 test`), xác nhận độ lệch trung bình chỉ `8,18 mm` và `0/181` ca có u thật nằm ở cả hai bên `x_mid`.
  3. Đã tạo mới 2 biểu đồ phân tích lỗi 300 DPI: **`fig7_pp3_scatter_raw_vs_pp3.png`** và **`fig8_dice0_failure_breakdown.png`**.

### 0.5. Gợi ý Phân bổ 17 Slides (Thời lượng ~15–18 phút)

| Slide | Chủ đề | Nội dung & Hình ảnh chính |
| :---: | :--- | :--- |
| **1** | Trang bìa | Tên đề tài chốt, Tên môn học, Thành viên nhóm, Giảng viên hướng dẫn |
| **2** | Lý do & Tầm quan trọng | Dịch tễ học GLOBOCAN 2022, vai trò DCE-MRI, 4 thách thức 3D toàn trường nhìn |
| **3** | Phát biểu bài toán (Toán học) | Input ($\mathcal{D}=\{(\mathbf{X}_i,\mathbf{Y}_i)\}_{i=1}^N$, $\mathbf{X}$) & Output ($\hat{\mathbf{Y}} \in \{0,1\}^{D\times H\times W}$) chuẩn hóa theo mẫu |
| **4** | Sơ đồ quy trình tổng thể | Mermaid/Pipeline End-to-End (`fig2_pipeline_overview.png` + lát cắt Input $\to$ Prob $\to$ Pred+GT) |
| **5** | Tiền xử lý (`Pre-processing`) | RAS, Resample 1 mm, Joint Z-score (công thức), 2 kênh $C_1, C_2 \to$ `IP1/IP2/IP3` (`fig1_input_physics.png`) |
| **6** | Kiến trúc Mô hình (`Modeling`) | `M1 (nnU-Net)`, `M2 (Attention U-Net 3D)`, `M3 (Swin UNETR 3D)`, `Dice+BCE Loss`, `Sliding-Window` |
| **7** | Hậu xử lý 3D (`Post-processing`) | Cơ sở giải phẫu 3 điểm, công thức `PP0` vs `PP3`, kiểm chứng mặt phẳng giữa `x_mid` (`fig5`) |
| **8** | Thiết lập: Bộ dữ liệu MAMA-MIA | 1.480 ca, 4 cohort, thống kê hãng máy / từ trường / subtype / đa ổ, chia `Train/Val/Test` |
| **9** | Thiết lập: Độ đo & Giao thức | Công thức `Dice`, `HD95`, `FP/ca`, `Lesion Recall`; giao thức 3 bước chọn `IP3` & `PP3` (`Zero Test Leakage`) |
| **10** | Thiết lập: Siêu tham số 3 giai đoạn | Bảng siêu tham số đầy đủ cho Pre-processing, Modeling (`96³`, `AdamW`, `bf16`), Post-processing (`PP3 id=8`) |
| **11** | KQ Phụ 1 & 2: Đầu vào & Hậu xử lý (`Val`) | Bảng Stage 1 (`IP1→IP2→IP3` đủ `Dice/HD95/FP`) + Learning curves (`fig3_learning_curves_stage1_2.png`) + Bảng `PP0..PP3` trên `Val` |
| **12** | KQ Chính trên `Test` (300 ca) | Bảng `M1/M2/M3` (`Raw PP0` vs `+PP3`) — so sánh `Dice`, `HD95`, `p95`, `FP/ca`, `Thời gian` |
| **13** | KQ Phụ 3: Phân tích Phân nhóm (`Test`) | Bảng theo Cohort, Size, Bilateral, Focality, Field Strength, Subtype (`fig6_subgroup_fairness.png`) |
| **14** | Đánh giá tổng hợp & Bối cảnh | Cấu hình tốt nhất vs tệ nhất; đặt cạnh MAMA-MIA Official Baseline (`0.7620 / 37.41 mm`) |
| **15** | Phân tích Ca Đúng & Ca Sai tiêu biểu | `ISPY2_427321`, `DUKE_420`, `DUKE_470`, `ISPY2_934906` vs `DUKE_718`, `DUKE_615` (`fig4`, `fig7`, `fig8`) |
| **16** | Ý tưởng Demo tương tác | Giao diện Streamlit/Gradio 3D Slice Viewer + TP/FP/FN + 3D Mesh + 3 ca preset |
| **17** | Tài liệu tham khảo & Q&A | 8 tài liệu chuẩn (`Scientific Data 2025`, `Nature Methods`, `MICCAI`, ...) |

---

## Phần 1: Lý do thực hiện & Tầm quan trọng của bài toán

### 1.1. Bối cảnh lâm sàng & Dịch tễ học
- **Gánh nặng ung thư vú toàn cầu (WHO / IARC — GLOBOCAN 2022):**
  - Khoảng **2,43 triệu ca mắc mới** (*2.434.087 ca*, đứng thứ 2 toàn cầu ở cả hai giới và là ung thư phổ biến nhất ở nữ giới; tỷ lệ chuẩn hóa theo tuổi ASR $\approx 47,8 / 100.000$).
  - Khoảng **693.660 ca tử vong** (đứng thứ 4 nguyên nhân tử vong do ung thư toàn cầu; ASR $\approx 12,9 / 100.000$).
- **Vai trò của ảnh DCE-MRI (Dynamic Contrast-Enhanced MRI) trước điều trị:**
  - Là phương thức hình ảnh có **độ nhạy cao nhất** trong phát hiện và đánh giá mức độ xâm lấn của khối u vú.
  - Ghi nhận động học ngấm thuốc đối quang từ qua nhiều pha thời gian (`Pre`, `Post1`, `Post2`, ...): mô u ác tính tăng sinh mạch mạnh nên ngấm thuốc nhanh ngay pha sớm `Post1`, tạo độ tương phản động học đặc trưng so với mô tuyến bình thường.
  - **Phân đoạn thể tích u 3D** là bước nền tảng cho lập kế hoạch phẫu thuật bảo tồn, xạ trị, định lượng thể tích u chức năng (*FTV*) và dự đoán đáp ứng hóa trị tân bổ trợ (*pCR*).

### 1.2. Thách thức kỹ thuật của bài toán
1. **Khoanh vùng 3D thủ công tốn thời gian & chủ quan:** Một ca MRI ngực gồm hàng trăm lát cắt 2D; việc gán nhãn thủ công đòi hỏi bác sĩ giàu kinh nghiệm và dễ có sai lệch giữa các người đọc.
2. **Biến thiên đa trung tâm (Multi-center Domain Shift):** Dữ liệu thu nhận từ nhiều bệnh viện với hãng máy khác nhau (`GE`, `SIEMENS`, `Philips`), từ trường (`1.5T` vs `3T`), mặt phẳng quét (`axial` vs `sagittal`) và độ phân giải voxel không đồng nhất.
3. **Nhiễu dương tính giả ở xa trên toàn trường nhìn (Full-Volume):** Khi không cắt trước vùng chứa u bằng nhãn chuyên gia (*no VOI cropping*), ảnh MRI 2 vú (*bilateral*) chứa tim, động mạch chủ, mạch máu thành ngực và mô tuyến nền ngấm thuốc (*BPE*) ở vú đối diện. Các cấu trúc này bắt thuốc mạnh tương tự khối u, gây hàng loạt đốm dương tính giả (FP) làm chỉ số sai số biên `HD95` vọt lên $>100\text{–}200\text{ mm}$.
4. **Hình thái u phức tạp:** Tỷ lệ **ung thư đa ổ (`multifocal`) lên tới ~38,6%**, nhiều **khối u nhỏ** ($\le 5.385,5\text{ mm}^3$), **viền thâm nhiễm mờ** và **lõi hoại tử trung tâm** không bắt thuốc tạo lỗ rỗng bên trong khối u.

### 1.3. Mục tiêu của đồ án (`SCB-TumorSeg`)
Xây dựng một quy trình phân đoạn u vú 3D toàn trường nhìn hoàn chỉnh, không dùng trộn nhiều mô hình (*no ensemble*), trong đó đánh giá tách bạch đóng góp của từng khâu:
1. **Tiền xử lý chuẩn hóa vật lý (`Pre-processing`):** Khảo sát ảnh hậu tiêm `Post1` so với ảnh hiệu động học `Post1 − Pre` và tổ hợp 2 kênh.
2. **Mô hình hóa 3D (`Modeling`):** Đối chứng 3 họ kiến trúc đại diện (`nnU-Net v2`, `Attention U-Net 3D`, `Swin UNETR 3D`).
3. **Hậu xử lý hình thái giải phẫu 3D (`Post-processing`):** Khử nhiễu dương tính giả ở xa, lấp lõi hoại tử nhưng vẫn bảo toàn các ổ u vệ tinh.

---

## Phần 2: Phát biểu bài toán & Sơ đồ quy trình dự án

### 2.1. Phát biểu toán học (Đồng bộ phong cách Slide mẫu)

* **Input:**
  1. Tập dữ liệu huấn luyện gồm có $N$ bệnh nhân đã được chuyên gia gán nhãn:
     $$\mathcal{D} = \left\{ \left(\mathbf{X}_i, \mathbf{Y}_i\right) \right\}_{i=1}^{N}$$
     - Tập các nhãn của $\mathcal{D}$ là: $\mathcal{L} = \{0, 1\}$, với $0$ là mô nền bình thường và $1$ là vùng tổn thương u vú.
     - Trong mỗi phần tử của $\mathcal{D}$:
       - $\mathbf{X}_i = \left\{ \mathbf{I}_i^{(0)}, \mathbf{I}_i^{(1)}, \dots, \mathbf{I}_i^{(T_i)} \right\} \in \mathcal{I}$ là chuỗi ảnh MRI 3D đa pha của bệnh nhân $i$, trong đó $\mathbf{I}_i^{(t)} \in \mathbb{R}^{D_i \times H_i \times W_i}$ ($\mathbf{I}_i^{(0)}$: pha tiền tiêm `Pre`, $\mathbf{I}_i^{(1)}$: pha hậu tiêm đầu `Post1`).
       - $\mathbf{Y}_i \in \mathcal{L}^{D_i \times H_i \times W_i}$ là mặt nạ phân đoạn 3D (*Expert Ground Truth*) biểu diễn vị trí và hình dạng khối u của bệnh nhân $i$.
  2. Một ca ảnh 3D DCE-MRI mới $\mathbf{X} \in \mathcal{I}$ (chỉ gồm chuỗi ảnh và cờ trường nhìn `bilateral_mri`).

* **Output:**
  $$\hat{\mathbf{Y}} = \left(\mathcal{P} \circ f_\theta\right)\!\left(\mathcal{T}(\mathbf{X})\right) \in \mathcal{L}^{D \times H \times W}$$
  trong đó:
  - $\mathcal{T}(\mathbf{X})$ là bước tiền xử lý đưa ảnh đa pha về tensor chuẩn hóa trên lưới đẳng hướng $1 \times 1 \times 1\text{ mm}$ hướng RAS.
  - $f_\theta$ là mô hình phân đoạn 3D sinh bản đồ xác suất liên tục $\hat{\mathbf{P}} \in [0, 1]^{D \times H \times W}$.
  - $\mathcal{P}$ là bước hậu xử lý hình thái giải phẫu 3D ánh xạ $\hat{\mathbf{P}} \mapsto \hat{\mathbf{Y}} \in \{0, 1\}^{D \times H \times W}$, sao cho vùng dự đoán $\hat{\mathbf{Y}}$ khớp tối đa với nhãn thật $\mathbf{Y}$ cả về độ chồng lấp thể tích (`Dice`) và sai số biên bề mặt (`HD95`).

### 2.2. Sơ đồ quy trình dự án (End-to-End Pipeline)

```mermaid
flowchart LR
    A["<b>1. INPUT (DCE-MRI 3D)</b><br/>Pre, Post1, Post2...<br/>(NIfTI đa trung tâm)"] --> B["<b>2. PRE-PROCESSING</b><br/>• Chuẩn hóa hướng RAS<br/>• Resample đẳng hướng 1×1×1 mm<br/>• Joint Z-score toàn bộ các pha<br/>→ 2 kênh cơ sở: C1 = Z(Post1),<br/>C2 = Z(Post1) − Z(Pre)<br/>(Thử IP1 / IP2 / IP3 → Chọn IP3)"]
    B --> C["<b>3. 3D MODELING</b><br/>Đầu vào IP3 [C1, C2] (2 kênh)<br/>• M1: nnU-Net v2 3D (31.2M)<br/>• M2: Attention U-Net 3D (16.7M)<br/>• M3: Swin UNETR 3D (62.2M)<br/>Train Patch 96³ | Infer Sliding-Window<br/>→ Bản đồ xác suất 3D P̂ ∈ [0,1]"]
    C --> D0["<b>4a. PP0 (Raw Baseline)</b><br/>Cắt ngưỡng p ≥ 0.5"]
    C --> D3["<b>4b. PP3 (Đề xuất CPU)</b><br/>• Khối chính C1 theo max Σ p_i<br/>• Giữ ổ phụ thỏa 3 đk giải phẫu<br/>• Lấp lỗ rỗng 3D (Fill Holes)"]
    D0 --> E["<b>5. OUTPUT & ĐÁNH GIÁ</b><br/>Mặt nạ dự đoán Ŷ + Ground Truth Y<br/>(Error Map TP/FP/FN, Dice, HD95,<br/>FP/ca, Lesion Recall)"]
    D3 --> E
```

**Hướng dẫn minh họa trực quan trên Slide 4:**
- Đặt **`fig2_pipeline_overview.png`** làm sơ đồ trung tâm.
- Kèm 1 dải lát cắt minh họa từ ca thực tế (`DUKE_420` hoặc `DUKE_470`): `Z(Post1)` & `Z(Post1)−Z(Pre)` $\to$ `Bản đồ xác suất 3D P̂` $\to$ `Mask PP0 (còn đốm FP xa)` vs `Mask PP3 + Ground Truth (TP xanh lá / FP đỏ / FN vàng)`.

---

## Phần 3: Phương pháp giải quyết

### 3.1. Tiền xử lý (`Pre-processing`) — 3 kỹ thuật chuẩn hóa $\to$ 2 kênh cơ sở / 3 cấu hình đầu vào

Toàn bộ dữ liệu được giữ nguyên toàn trường nhìn (*full-volume*, không dùng expert mask để cắt VOI, không áp dụng lọc NLM hay cắt ngưỡng phần trăm để bảo toàn tín hiệu ngấm thuốc):

1. **Chuẩn hóa hướng không gian RAS (*Right – Anterior – Superior*):**
   - Tái định hướng ma trận thể tích ảnh và nhãn chuyên gia về hệ tọa độ giải phẫu chuẩn RAS, giữ nguyên hệ tọa độ vật lý (*affine*).
2. **Tái lấy mẫu đẳng hướng $1 \times 1 \times 1\text{ mm}$ (*Isotropic Resampling*):**
   - Đưa tất cả các pha ảnh và nhãn về cùng lưới tham chiếu vật lý của pha `Post1` với kích thước voxel $\mathbf{s} = (1.0, 1.0, 1.0)\text{ mm}$:
     - Ảnh cường độ: nội suy tuyến tính 3D (*trilinear*).
     - Nhãn chuyên gia: nội suy láng giềng gần nhất (*nearest-neighbor*) để bảo toàn giá trị nhị phân $\{0, 1\}$.
   - Kiểm tra khớp kích thước, `spacing`, `origin` và `direction` giữa `Pre` và `Post1` trước khi trừ ảnh. Nhờ lưới $1\text{ mm}^3$, **1 voxel tương đương chính xác $1\text{ mm}^3$ thể tích vật lý**.
3. **Chuẩn hóa Z-score chung theo ca (*Joint Multi-phase Z-score*):**
   - Tính một cặp $(\mu_i, \sigma_i)$ duy nhất trên tập hợp toàn bộ voxel của **tất cả các pha** từ `Pre` ($\mathbf{I}_i^{(0)}$) đến pha cuối ($\mathbf{I}_i^{(T_i)}$) của bệnh nhân $i$:
     $$\mu_i = \frac{1}{|\Omega_i|} \sum_{t=0}^{T_i} \sum_{v \in \mathcal{V}_i} I_i^{(t)}(v), \qquad \sigma_i = \sqrt{\frac{1}{|\Omega_i|} \sum_{t=0}^{T_i} \sum_{v \in \mathcal{V}_i} \left(I_i^{(t)}(v) - \mu_i\right)^2}$$
     $$Z\!\left(\mathbf{I}_i^{(t)}\right) = \frac{\mathbf{I}_i^{(t)} - \mu_i}{\sigma_i + \varepsilon}, \qquad \varepsilon = 10^{-8}$$
   - *Ý nghĩa:* Giữ nguyên độ chênh cường độ động học giữa `Pre` và `Post1` (khác với chuẩn hóa riêng từng pha vốn làm biến dạng hiệu số). Các pha `Post2` trở đi chỉ tham gia tính $(\mu_i, \sigma_i)$, không đưa vào làm kênh ảnh mô hình.

* **Sản phẩm sau tiền xử lý — 2 kênh ảnh cơ sở & 3 cấu hình đầu vào (`IP1`, `IP2`, `IP3`):**
  - Hai kênh cơ sở:
    - **Kênh 1 (Ngấm thuốc tuyệt đối + Giải phẫu):** $C_1 = Z(\text{Post1})$
    - **Kênh 2 (Ảnh hiệu động học giữ dấu):** $C_2 = Z(\text{Post1}) - Z(\text{Pre})$
  - Ba cấu hình đầu vào thử nghiệm trên `M1`:

| Cấu hình | Tensor đầu vào | Số kênh | Ý nghĩa vật lý |
| :--- | :--- | :---: | :--- |
| **`IP1`** | $\mathbf{X}_{\text{IP1}} = [C_1]$ | 1 | Chỉ giữ ảnh `Post1` (trùng định dạng pha validation trong paper MAMA-MIA) |
| **`IP2`** | $\mathbf{X}_{\text{IP2}} = [C_2]$ | 1 | Triệt tiêu mô mỡ/mô nền sáng sẵn trên T1; giữ dấu âm/dương của độ tăng cường thuốc, nhưng mất ranh giới giải phẫu nền |
| **`IP3` (Khóa chọn)** | $\mathbf{X}_{\text{IP3}} = [C_1, C_2]$ | **2** | **Đầu vào chính thức cho `M1, M2, M3`:** kết hợp ngữ cảnh giải phẫu ($C_1$) và tín hiệu động học ngấm thuốc ($C_2$) |

*(Minh họa slide: chèn **`fig1_input_physics.png`** kèm biểu đồ phân bố cường độ voxel trong u so với mô nền).*

---

### 3.2. Mô hình hóa (`Modeling`) — Từ `IP3` (2 kênh) qua 3 kiến trúc 3D $\to$ Bản đồ xác suất 3D

Khi huấn luyện, từ tensor `IP3` $\in \mathbb{R}^{2 \times D \times H \times W}$, hệ thống cắt các khối 3D (*patches*) kích thước $96 \times 96 \times 96$ (`positive_patch_probability = 0.5`) đưa qua 3 kiến trúc đại diện 3 trường phái:

1. **`M1` — nnU-Net v2 3D (`PlainConvUNet`, 6 tầng, `31.2M` params):**
   - Kênh đặc trưng: `[32, 64, 128, 256, 320, 320]`, chuẩn hóa `InstanceNorm3d` + `LeakyReLU`.
   - Đại diện kiến trúc CNN 3D chuẩn mực với *inductive bias* không gian cục bộ mạnh, tái lập cấu hình `3d_fullres` của MAMA-MIA.
2. **`M2` — Attention U-Net 3D (5 tầng, `16.7M` params):**
   - Kênh đặc trưng: `[32, 64, 128, 256, 320]`, nhẹ hơn `M1` gần một nửa (`16.7M` vs `31.2M`).
   - Gắn **Attention Gate** tại các nhánh *skip connection* để tự động học bản đồ trọng số $\alpha_i^l \in [0, 1]$, nhấn mạnh vùng u và triệt tiêu nhiễu nền tuyến vú trước khi nối sang decoder:
     $$q_{\text{att}}^l = \boldsymbol{\psi}^T \, \sigma_1\!\left(\mathbf{W}_x^T \mathbf{x}_i^l + \mathbf{W}_g^T \mathbf{g}_i + \mathbf{b}_g\right) + b_\psi, \qquad \alpha_i^l = \sigma_2\!\left(q_{\text{att}}^l\right), \qquad \hat{\mathbf{x}}_i^l = \alpha_i^l \cdot \mathbf{x}_i^l$$
     *(với $\mathbf{x}_i^l$: đặc trưng encoder tầng $l$; $\mathbf{g}_i$: tín hiệu cổng từ tầng sâu; $\sigma_1$: ReLU; $\sigma_2$: Sigmoid).*
3. **`M3` — Swin UNETR 3D (`feature_size = 48`, `62.2M` params):**
   - Kiến trúc lai **Swin Transformer 3D (Encoder) + CNN (Decoder)**: chia khối $96^3$ thành các patch token và áp dụng cơ chế tự chú ý cửa sổ trượt 3D (*W-MSA / SW-MSA*) nhằm nắm bắt phụ thuộc tầm xa trên toàn thể tích.

* **Hàm mất mát huấn luyện (`DiceBCELoss`):**
  $$\mathcal{L}(\hat{\mathbf{P}}, \mathbf{Y}) = \underbrace{\left(1 - \frac{2 \sum_{v} \hat{P}_v Y_v + \epsilon_s}{\sum_{v} \hat{P}_v + \sum_{v} Y_v + \epsilon_s}\right)}_{\mathcal{L}_{\text{Dice}}} + \underbrace{\left(-\frac{1}{V} \sum_{v} \left[ Y_v \log \hat{P}_v + (1 - Y_v) \log(1 - \hat{P}_v) \right]\right)}_{\mathcal{L}_{\text{BCE}}}$$
* **Cơ chế suy luận toàn trường nhìn & Đầu ra:**
  - Quét cửa sổ trượt $96^3$ với độ chồng lấn `sw_overlap = 0.5` và **trọng số trộn Gaussian** (*Gaussian sliding-window blending*) để làm mượt vùng biên giữa các cửa sổ, sau đó áp dụng hàm $\sigma(z) = \frac{1}{1+e^{-z}}$.
  - **Đầu ra của Modeling:** Một **bản đồ xác suất 3D** $\hat{\mathbf{P}} \in [0, 1]^{D \times H \times W}$ (`<CASE_ID>_prob.nii.gz`).

---

### 3.3. Hậu xử lý (`Post-processing`) — 2 nhánh đối chứng (`PP0` vs `PP3`) $\to$ Mặt nạ cuối $\hat{\mathbf{Y}}$

Từ cùng bản đồ xác suất $\hat{\mathbf{P}}$, đối chứng trực tiếp 2 nhánh đầu ra chạy thuần CPU:

1. **Nhánh 1 — `PP0` (Raw Baseline):**
   $$\hat{\mathbf{Y}}_{\text{PP0}}(v) = \mathbb{I}\!\left(\hat{P}(v) \ge 0.5\right)$$
   *(Cắt ngưỡng cứng trực tiếp, giữ nguyên mọi đốm dương tính giả ở xa và các lỗ rỗng bên trong khối u).*

2. **Nhánh 2 — `PP3` (*Multifocal-Aware Anatomical CC + 3D Fill Holes* — cấu hình cao nhất, `config_id = 8`):**
   - **Bước 1 — Phân cụm liên thông 26-lân cận:** Tạo mask ứng viên $\mathbf{M}_0 = \mathbb{I}(\hat{\mathbf{P}} \ge \tau)$ ($\tau = 0.5$), trích tập thành phần liên thông 3D $\mathcal{C} = \text{CC}_{26}(\mathbf{M}_0)$.
   - **Bước 2 — Chọn khối u chính $C_1$ theo tổng xác suất tích lũy:**
     $$C_1 = \arg\max_{C \in \mathcal{C}_{\text{valid}}} \sum_{v \in C} \hat{P}(v), \qquad \mathcal{C}_{\text{valid}} = \begin{cases} \{C \in \mathcal{C} \mid \text{Vol}(C) \ge V_{\min}\}, & \text{nếu khác rỗng} \\ \mathcal{C}, & \text{ngược lại (fallback tránh } \hat{\mathbf{Y}} = \emptyset\text{)} \end{cases}$$
     *(Chọn theo $\sum \hat{P}(v)$ ưu việt hơn đếm voxel thuần túy vì tránh chọn nhầm dải nhiễu mạch máu loang rộng nhưng xác suất thấp).*
   - **Bước 3 — Giữ thêm ổ u vệ tinh $C_k \neq C_1$ (bảo toàn u đa ổ):** Chỉ giữ $C_k$ khi thỏa **đồng thời 3 điều kiện giải phẫu**:
     1. *Đủ thể tích tuyệt đối & tương đối:* $\text{Vol}(C_k) \ge V_{\text{sec}}$ **và** $\text{Vol}(C_k) \ge \alpha \cdot \text{Vol}(C_1)$
     2. *Đủ độ tự tin tại đỉnh:* $\max_{v \in C_k} \hat{P}(v) \ge \tau_{\text{peak}}$
     3. *Gần về giải phẫu & cùng bên vú:* khoảng cách bề mặt $d_{\text{surf}}(C_k, C_1) \le R_{\max}$ (tính bằng `cKDTree`), và với ảnh 2 vú (`bilateral_mri = 1`), toàn bộ hộp bao trục $x$ của $C_k$ phải nằm cùng phía với tâm khối $C_1$ so với mặt phẳng giữa $x_{\text{mid}} = \frac{W - 1}{2}$.
   - **Bước 4 — Lấp lỗ rỗng 3D:** Áp dụng $\hat{\mathbf{Y}}_{\text{PP3}} = \text{FillHoles}_{3D}\!\left(C_1 \cup \bigcup_{k \in \mathcal{K}_{\text{valid}}} C_k\right)$ để điền đầy vùng lõi hoại tử trung tâm của khối u.

* **Kiểm chứng giả định hình học mặt phẳng giữa (`x_mid = (W−1)/2`) của `PP3` (trên toàn bộ 181 ca `bilateral_mri` của `Val + Test`):**
  - Độ lệch trung bình giữa trọng tâm cơ thể (tính bằng phân ngưỡng Otsu trên `Post1`) và $x_{\text{mid}}$ chỉ là **`8,18 mm`** (`val: 6,53 mm`, `test: 8,70 mm`; trung vị **`7,09 mm`**, `p95 = 20,36 mm`, tối đa `33,42 mm`; chỉ `10/181 = 5,5%` ca lệch $> 20\text{ mm}$).
  - **`0 / 181` ca** có tổn thương thật ($\ge 50\text{ mm}^3$) nằm ở cả hai bên $x_{\text{mid}}$ (kể cả trong `13/181` ca có nhãn lâm sàng `bilateral_breast_cancer = 1`, nhãn GT MAMA-MIA chỉ khoanh tổn thương chính một bên).
  - Chỉ **`1 / 181` ca** (`ISPY2_706169` ở `val`; `0/138` ở `test`) có GT cắt qua $x_{\text{mid}}$. Ngay cả ở ca có độ lệch khung hình lớn nhất (`ISPY2_318293`, lệch `33,42 mm`, u cách $x_{\text{mid}}$ `6,0 mm`), `PP3` vẫn cải thiện mạnh (`M2 Dice: 0,284 → 0,680`). $\Rightarrow$ Giả định $x_{\text{mid}}$ **hợp lệ và an toàn trên dữ liệu thực tế**.

*(Minh họa slide: chèn **`fig5_postprocessing_2d_3d.png`**).*

---

## Phần 4: Thiết lập thực nghiệm

### 4.1. Bộ dữ liệu (`MAMA-MIA`)

- **Tên bộ dữ liệu:** **MAMA-MIA** (*A large-scale multicenter breast cancer DCE-MRI benchmark dataset with expert segmentations*, Garrucho et al., *Scientific Data*, 2025), tổng hợp ảnh DCE-MRI vú trước điều trị từ 4 nghiên cứu trên TCIA (`ISPY2`, `DUKE`, `ISPY1`, `NACT`).
- **Quy mô thực nghiệm:** **1.480 bệnh nhân hợp lệ** (từ 1.506 ca gốc; loại bỏ các ca lỗi đồng bộ/thiếu pha trong quá trình tiền xử lý `full_volume_v1`).

**Thống kê chi tiết bộ dữ liệu (`n = 1.480`, trích từ `data/splits/splits_metadata.csv`):**

| Đặc trưng | Thống kê phân bố chi tiết |
| :--- | :--- |
| **Trung tâm / Cohort (4)** | `ISPY2`: **980** (66,2%) \| `DUKE`: **288** (19,5%) \| `ISPY1`: **166** (11,2%) \| `NACT`: **46** (3,1%) |
| **Hãng máy MRI (3)** | `GE`: **941** (63,6%) \| `SIEMENS`: **410** (27,7%) \| `Philips`: **129** (8,7%) |
| **Cường độ từ trường (2)** | `1.5T`: **1.061** (71,7%) \| `3.0T`: **419** (28,3%) |
| **Hướng quét gốc (2)** | `Axial`: **1.268** (85,7%) \| `Sagittal`: **212** (14,3%) |
| **Trường nhìn chụp (2)** | `Unilateral` (1 vú): **1.016** (68,6%) \| `Bilateral` (2 vú): **464** (31,4% — gồm toàn bộ `DUKE`) |
| **Phân nhóm sinh học (4)** | `Luminal`: **747** (50,5%) \| `Triple Negative`: **499** (33,7%) \| `HER2-enriched`: **169** (11,4%) \| `HER2-pure`: **65** (4,4%) |
| **Hình thái & Kích thước u** | Đa ổ (`multifocal`): **~38,6%** (trên `train+val` có nhãn); Ngưỡng u nhỏ từ tập train: $Q_{25}^{\text{train}} = \mathbf{5.385,5\text{ mm}^3}$ |

- **Thông tin dùng làm đầu vào:**
  - **Đưa vào mô hình:** Hai pha `Pre` và `Post1` (tạo cấu hình `IP1/IP2/IP3`); các pha `Post2` trở đi chỉ góp vào tính $(\mu_i, \sigma_i)$ chuẩn hóa Z-score.
  - **Đưa vào hậu xử lý (`PP3`):** Bản đồ xác suất 3D $\hat{\mathbf{P}}$, `spacing = (1,1,1) mm` và cờ trường nhìn `bilateral_mri`.
  - **Chỉ dùng để huấn luyện / chấm điểm / phân tích nhóm:** `Expert mask` (nhãn ground truth) và metadata lâm sàng (`dataset`, `tumor_subtype`, `manufacturer`, `field_strength`, `multifocal_cancer`, `age`).

### 4.2. Độ đo đánh giá (Metrics)

1. **Dice Similarity Coefficient (DSC) — Đánh giá độ chồng lấp thể tích:**
   $$\text{DSC}(\hat{\mathbf{Y}}, \mathbf{Y}) = \frac{2 \, |\hat{\mathbf{Y}} \cap \mathbf{Y}|}{|\hat{\mathbf{Y}}| + |\mathbf{Y}|} \in [0, 1]$$
   - *Ý nghĩa:* Bằng `1` khi trùng khớp tuyệt đối, bằng `0` khi không giao nhau. Phản ánh tốt độ phủ vùng khối u chính nhưng kém nhạy với các đốm dương tính giả nhỏ nằm ở xa.

2. **95th Percentile Hausdorff Distance ($\text{HD95}$, mm) — Đánh giá độ chính xác biên bề mặt:**
   $$d(a, S_B) = \min_{b \in S_B} \|a - b\|_2, \qquad \text{HD95}(\hat{\mathbf{Y}}, \mathbf{Y}) = \max\Big\{ P_{95}\big(\{d(a, S_{\mathbf{Y}})\}_{a \in S_{\hat{\mathbf{Y}}}}\big), \; P_{95}\big(\{d(b, S_{\hat{\mathbf{Y}}})\}_{b \in S_{\mathbf{Y}}}\big) \Big\}$$
   - *Ý nghĩa:* Đo khoảng cách bề mặt đối xứng tại phân vị thứ 95 theo $\text{mm}$ (càng nhỏ càng tốt, loại trừ 5% điểm nhiễu ngoại lai cực đoan). Cực kỳ nhạy với các đốm dương tính giả ở xa khối u. Các ca dự đoán rỗng được tách riêng vào **`HD95 = inf`** và **`empty_prediction_rate`**.

3. **Các độ đo cấp độ tổn thương (Lesion-level):**
   - **`FP / ca`:** Số thành phần liên thông dương tính giả trung bình trên mỗi bệnh nhân (không giao với GT).
   - **`Lesion Recall`:** Tỷ lệ cụm khối u thật trong GT được mô hình chạm trúng: $\frac{\text{Detected GT Components}}{\text{Total GT Components}}$ (báo cáo cả `real_lesion_recall` khi lọc bỏ "hạt bụi tái mẫu" $< 50\text{ mm}^3$ trên lưới `val`).

### 4.3. Giao thức Chia dữ liệu, Huấn luyện & Đánh giá (`Zero Test Leakage`)

**Phân chia dữ liệu (`1.480` ca):**

| Tập | Số ca (`%`) | `DUKE` | `ISPY1` | `ISPY2` | `NACT` | Vai trò trong quy trình |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Train`** | **1.003** (`67,8%`) | 168 | 85 | 722 | 28 | Tách 85% phân tầng theo cohort từ tập train gốc MAMA-MIA $\to$ huấn luyện mô hình |
| **`Validation`** | **177** (`12,0%`) | 29 | 16 | 127 | 5 | Tách 15% phân tầng từ tập train gốc $\to$ chọn `best.pt`, chọn `IP`, so `M1/M2/M3`, khóa `PP` |
| **`Test`** | **300** (`20,3%`) | 91 | 65 | 131 | 13 | Giữ nguyên tập test chuẩn của MAMA-MIA $\to$ **đánh giá duy nhất 1 lần cuối sau khi khóa cấu hình** |

**Giao thức thực nghiệm 3 bước (Chọn tối ưu tuần tự, tránh rò rỉ tập Test):**
1. **Bước 1 — Chọn cấu hình đầu vào (IP) trên `M1`:** Huấn luyện `M1` lần lượt với `IP1`, `IP2`, `IP3` trên cùng split `Train/Val` $\to$ chọn `IP` có hiệu quả cao nhất trên `Val` (`IP3`, `select-input`) rồi **giữ cố định `IP3`** để huấn luyện và so sánh `M2` và `M3` (đảm bảo công bằng biến đầu vào và tránh tốn kém chi phí huấn luyện $3 \times 3$ tổ hợp).
2. **Bước 2 — Chọn & khóa Hậu xử lý (PP) trên `Val` (`177` ca):** Suy luận `val` cho `M1, M2, M3`. Quét **18 cấu hình `PP0..PP3`** trên `M2` và kiểm tra chéo trên `M1` (giữ `M3` làm mô hình kiểm chứng ẩn *unseen* khi chọn tham số). Chọn cấu hình thỏa đồng thời 5 điều kiện vượt `PP0` trên cả `M2` & `M1` (`Dice >`, `HD95 <`, `HD95_inf <=`, `FP/ca <`, `Empty <=`) và bảo toàn `multifocal_real_lesion_recall >= PP2` $\to$ khóa **`PP3 (config_id=8)`** vào `postprocessing_config.json`.
3. **Bước 3 — Đánh giá chốt cuối trên `Test` (`300` ca):** Chạy suy luận GPU **đúng 1 lần** cho `M1_IP3`, `M2_IP3`, `M3_IP3` trên tập `Test` để thu bản đồ xác suất và kết quả **`Raw (PP0)`**, sau đó áp dụng trực tiếp cấu hình **`PP3 (id=8)`** đã khóa (thuần CPU) trên cùng các bản đồ xác suất để đối chứng công bằng **`Raw` vs `+PP3`**.

### 4.4. Siêu tham số cấu hình cho cả 3 giai đoạn

| Giai đoạn | Siêu tham số | Giá trị cấu hình chính thức | Ghi chú |
| :--- | :--- | :--- | :--- |
| **Pre-processing** | Hướng & Spacing | `RAS`, `[1.0, 1.0, 1.0] mm` | Trilinear (ảnh), Nearest-neighbor (mask) |
| | Z-score & Kiểu | `zscore_eps = 1e-8`, `float32` | Chung $(\mu_i, \sigma_i)$ toàn bộ pha của ca |
| | Tách Val & Seed | `val_ratio = 0.15`, `seed = 42` | Phân tầng theo cohort |
| **Modeling (Train)** | Patch & Sampling | `patch_size = [96, 96, 96]`, `pos_prob = 0.5`, `patches_per_case = 1` | Cân bằng 50% patch chứa u / 50% ngẫu nhiên |
| | Effective Batch Size | **`8`** (`M1, M2`: `batch=8`; `M3`: `batch=4, grad_accum=2`) | Tương đương toán học nhờ `InstanceNorm3d`/`LayerNorm` |
| | Optimizer & LR | `AdamW (lr=3e-4, weight_decay=1e-5)` + `LinearWarmupCosineAnnealingLR` | `warmup = 5 epochs`, `max_epochs = 120`, `AMP bfloat16` |
| | Augmentation (Train) | `RandFlip3D (p=0.5/trục)`, `RandRotate90 (p=0.3)`, `RandScaleIntensity (±10%, p=0.5)` | Không áp dụng ở `Val`/`Test` |
| | Early Stopping & Val | `patience = 25`, `min_epochs = 40`, `val_interval = 5` | `sw_overlap = 0.25` lúc train val; `best.pt` theo `val_dice` |
| **Inference (Eval)** | Cửa sổ trượt toàn ảnh | `patch_size = 96³`, `sw_overlap = 0.5`, trộn **Gaussian** | Cắt ngưỡng thô `0.5` tạo `PP0` |
| **Post-processing** | Tham số khóa `PP3 (id=8)` | `threshold = 0.5`, `v_min = 150 mm³`, `v_sec = 150 mm³`, `alpha = 0.05`, `peak = 0.7`, `r_max = 40 mm` | `min_gt_lesion_mm3 = 50.0`, `selection_rule = vs_pp2_multifocal` |

---

## Phần 5: Kết quả thực nghiệm & Đánh giá / Nhận xét

### 5.1. Bảng kết quả thực nghiệm chính trên tập `Test` (300 ca, `sw_overlap = 0.5`)

| Mô hình | Chế độ | Mean Dice ± SD | Median Dice [IQR] | Mean HD95 (mm) | Median HD95 [IQR] | p95 HD95 (mm) | `HD95=inf` / Empty | `FP / ca` | `Lesion Recall` | Thời gian (GPU / CPU) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1` (nnU-Net)** | `Raw (PP0)` | `0.6990 ± 0.2162` | `0.7614 [0.588, 0.861]` | `91.67` | `72.18 [5.95, 167.60]` | `237.81` | `0 / 0%` | `10.99` | `0.2106` | `37.8p` GPU |
| **`M1` (nnU-Net)** | **`+ PP3`** | **`0.7206 ± 0.2882`** (`+2.16%`) | **`0.8435 [0.701, 0.898]`** | `23.23` (`-74.7%`) | **`5.43 [2.83, 18.45]`** | `147.86` | `0 / 0%` | **`0.20`** (`-98.2%`) | `0.1750` | `7.6p` CPU |
| **`M2` (Attn U-Net)** | `Raw (PP0)` | `0.6962 ± 0.2358` | `0.7847 [0.591, 0.865]` | `79.25` | `52.21 [5.11, 148.45]` | `219.40` | `0 / 0%` | `9.90` | `0.2119` | `34.0p` GPU |
| **`M2` (Attn U-Net)** | **`+ PP3`** | `0.7160 ± 0.2912` (`+1.98%`) | `0.8417 [0.693, 0.898]` | **`22.21`** (`-72.0%`) | `5.79 [2.83, 18.27]` | **`118.65`** | `0 / 0%` | `0.21` (`-97.9%`) | **`0.1826`** | `8.3p` CPU |
| **`M3` (Swin UNETR)** | `Raw (PP0)` | `0.6547 ± 0.2524` | `0.7448 [0.497, 0.847]` | `94.28` | `79.10 [7.05, 168.98]` | `241.13` | `0 / 0%` | `10.47` | `0.1759` | `84.4p` GPU |
| **`M3` (Swin UNETR)** | **`+ PP3`** | `0.6685 ± 0.3216` (`+1.38%`) | `0.8132 [0.602, 0.891]` | `30.83` (`-67.3%`) | `7.41 [3.00, 23.41]` | `157.72` | `0 / 0%` | `0.25` (`-97.6%`) | `0.1484` | `6.6p` CPU |

---

### 5.2. Các bảng kết quả phụ theo từng nhóm

#### Bảng phụ 1 — Stage 1: So sánh 3 cấu hình đầu vào trên `M1` (`Val`, 177 ca, chuẩn `sw_overlap = 0.5`)
| Cấu hình | Đầu vào | Số kênh | Best Val Dice *(lúc train `0.25`)* | Mean Dice (`eval 0.5`) | Median Dice | Mean HD95 (mm) | Median HD95 (mm) | p95 HD95 (mm) | `FP / ca` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_IP1` | $Z(\text{Post1})$ | 1 | `0.5907` (Ep 120) | `0.6254` | `0.6911` | `88.99` | `76.13` | `242.14` | `21.41` |
| `M1_IP2` | $Z(\text{Post1}) - Z(\text{Pre})$ | 1 | `0.6763` (Ep 65) | `0.6982` (`+7.28%`) | `0.7856` | `74.52` (`-16.3%`) | `52.40` (`-31.2%`) | `215.21` | `7.47` (`-65.1%`) |
| **`M1_IP3`** | **`[C1, C2]`** | **2** | **`0.7003`** (Ep 100) | **`0.7107`** (`+8.53%`) | **`0.8244`** | **`65.96`** (`-25.9%`) | **`28.23`** (`-62.9%`) | **`204.70`** | **`6.54`** (`-69.5%`) |

*(Ý nghĩa nổi bật: Phép trừ pha `IP2` triệt tiêu nền tĩnh giúp giảm ngay **65,1%** cụm FP từ `21.41 → 7.47/ca`; việc ghép thêm kênh giải phẫu trong `IP3` tiếp tục giảm `Median HD95` từ `52.40 → 28.23 mm` và đẩy `Median Dice` lên `0.8244`).*

#### Bảng phụ 2 — Stage 2: So sánh hiệu quả huấn luyện 3 Backbone trên `IP3` (`Val`, 177 ca)
*(Chèn **`fig3_learning_curves_stage1_2.png`**)*

| Backbone | Params | Effective Batch | Best Val Dice *(train `0.25`)* | Best Epoch / Last Epoch | Thời gian train (Colab L4) | `Val` Raw (`0.5`) Dice / HD95 | `Val` `+PP3` Dice / HD95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1` (`nnU-Net`) | `31.2M` | `8` (`8×1`) | `0.7003` | `100 / 120` | `6g 00p` | `0.7107` / `65.96 mm` | `0.7130` / `27.43 mm` |
| **`M2` (`Attn U-Net 3D`)** | **`16.7M`** | `8` (`8×1`) | **`0.7152`** | `90 / 115` *(ES)* | `~4g 47p` | **`0.7230`** / **`64.15 mm`** | **`0.7340`** / **`23.66 mm`** |
| `M3` (`Swin UNETR 3D`) | `62.2M` | `8` (`4×1, acc=2`) | `0.6730` | `50 / 75` *(ES)* | `9g 57p` | `0.6818` / `75.65 mm` | `0.6906` / `27.77 mm` |

#### Bảng phụ 3 — Stage 3: Quét cấu hình Hậu xử lý trên `Validation` (`177` ca, đại diện 4 bậc `PP0..PP3`)
| Mô hình | Cấu hình PP | Mean Dice | Median Dice | Mean HD95 (mm) | Median HD95 (mm) | `FP / ca` | `Real Lesion Recall` / `Multifocal` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M2_IP3`** | `PP0` (Raw, $\tau=0.5$) | `0.7230` | `0.8226` | `64.15` | `41.60` | `7.35` | `0.871` / `0.830` |
| **`M2_IP3`** | `PP1` (Hysteresis `0.4/0.6`) | `0.7185` | — | `64.78` | — | `3.12` | `0.871` / `0.830` |
| **`M2_IP3`** | `PP2` (LCC $\tau=0.5$ + Fill) | **`0.7377`** | — | **`19.46`** | — | **`0.12`** | `0.720` / `0.580` |
| **`M2_IP3`** | **`PP3 (id=8, Khóa)`** | **`0.7340`** | **`0.8686`** | **`23.66`** | **`4.24`** | **`0.28`** | **`0.742`** / **`0.600`** |
| **`M1_IP3`** | `PP0` $\to$ **`PP3 (id=8)`** | `0.7107 → 0.7130` | `0.8244 → 0.8686` | `65.96 → 27.43` | `28.23 → 4.90` | `6.54 → 0.25` | `0.844 → 0.716` / `0.74 → 0.58` |
| **`M3_IP3`** *(unseen)* | `PP0` $\to$ **`PP3 (id=8)`** | `0.6818 → 0.6906` | `0.7989 → 0.8598` | `75.65 → 27.77` | `55.75 → 4.58` | `7.33 → 0.32` | — |

#### Bảng phụ 4 — Phân tích phân nhóm trên tập `Test` (300 ca, sau `+PP3`)
*(Chèn hình **`fig6_subgroup_fairness.png`**)*

| Trục phân nhóm | Nhóm (`n`) | `M1_IP3 + PP3` (Dice / HD95 mm) | `M2_IP3 + PP3` (Dice / HD95 mm) | `M3_IP3 + PP3` (Dice / HD95 mm) | Nhận xét chính |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Cohort** | `DUKE` (`91`) | `0.6085` / `44.46` | **`0.6264` / `37.27`** | `0.5214` / `57.28` | Khó nhất (100% 2 vú, nhiều ca 3T) |
| | `ISPY1` (`65`) | `0.7387` / `14.03` | `0.7402` / `14.80` | **`0.7442` / `13.03`** | Cả 3 mô hình đồng đều cao |
| | `ISPY2` (`131`) | **`0.7843` / `14.38`** | `0.7712` / `15.70` | `0.7232` / `23.18` | Cohort lớn nhất, `M1` dẫn đầu |
| | `NACT` (`13`) | **`0.7732` / `9.80`** | `0.6658` / `19.47` | `0.7683` / `11.69` | `NACT` cỡ mẫu nhỏ (`13` ca) |
| **Kích thước** | `Other (> Q25)` (`222`) | **`0.7783`** / `16.46` | `0.7706` / **`15.89`** | `0.7284` / `22.17` | Độ chính xác cao & ổn định |
| | `Small (≤ Q25)` (`78`) | `0.5564` / `42.49` | **`0.5606` / `40.22`** | `0.4978` / `55.47` | Nhóm dễ bỏ sót / mất sau `PP3` |
| **Trường nhìn** | `Unilateral` (`162`) | **`0.7745` / `11.29`** | `0.7464` / `15.43` | `0.7366` / `16.94` | `HD95` rất thấp (`11–17 mm`) |
| | `Bilateral` (`138`) | `0.6573` / `37.24` | **`0.6803` / `30.17`** | `0.5886` / `47.12` | `M2` nổi trội hơn rõ ở ảnh 2 vú |
| **Tính đa ổ** | `Unifocal` (`160`) | **`0.7521`** / `22.36` | `0.7389` / **`21.61`** | `0.6885` / `29.46` | — |
| | `Multifocal` (`82`) | `0.6500` / `31.65` | **`0.6574` / `28.77`** | `0.5792` / `46.25` | `M2` nhỉnh hơn ở đa ổ |
| **Từ trường** | `1.5T` (`218`) / `3.0T` (`82`) | `0.7256` / `0.7075` | **`0.7366`** / `0.6611` | `0.6969` / `0.5929` | Ca `3.0T` nhiễu nền & FP nhiều hơn |
| **Subtype** | `TNBC` (`92`) / `Luminal` (`144`) | **`0.7480`** / **`0.7238`** | `0.7348` / `0.7203` | `0.6979` / `0.6651` | `HER2-pure` (`21` ca) thấp nhất (`0.61–0.64`) |

#### Bảng phụ 5 — Đặt trong bối cảnh MAMA-MIA Official Baseline
| Phương pháp | Thiết lập huấn luyện | Ensemble | Mean Dice | Mean HD95 (mm) |
| :--- | :--- | :---: | :---: | :---: |
| **MAMA-MIA Official (`nnU-Net`)** | Đa pha + ảnh hiệu làm biến thể lúc train, patch lớn hơn | 5-fold Ensemble | `0.7620` | `37.41` |
| **Đồ án — `M1_IP3 + PP3`** | Chỉ 2 pha `Pre, Post1`, `patch 96³` | **Không (1 model)** | `0.7206` | `23.23` |
| **Đồ án — `M2_IP3 + PP3`** | Chỉ 2 pha `Pre, Post1`, `patch 96³`, `16.7M` params | **Không (1 model)** | `0.7160` | **`22.21`** |

*(Ghi chú: Đối chiếu bối cảnh để thấy rõ năng lực kéo giảm `HD95` của `PP3` ngay trên 1 mô hình đơn lẻ `96³`; không so trực tiếp do khác split nội bộ và không dùng 5-fold ensemble).*

---

### 5.3. Đánh giá tổng quan: Cấu hình nào tốt, cấu hình nào tệ?

* **Cấu hình & Thành phần TỐT NHẤT:**
  1. **Đầu vào `IP3 = [Z(Post1), Z(Post1) − Z(Pre)]`:** Tạo bước nhảy lớn nhất ngay từ dữ liệu (`Val Dice: 0.6254 → 0.7107`, `Median HD95: 76.13 → 28.23 mm`, giảm `69,5%` số cụm FP trước cả khi hậu xử lý).
  2. **Hậu xử lý `PP3 (config_id=8)`:** Đóng góp cải thiện lớn nhất toàn hệ thống trên tập `Test` — giảm **`67,3%–74,7%` Mean HD95** (`88,9%–92,5%` Median HD95), dọn **`97,6%–98,2%` số cụm FP/ca**, đồng thời nâng Mean Dice thêm **`+1,38%` đến `+2,16%`** (`Median Dice +5,70%` đến `+8,21%`) trên cả 3 mô hình (kể cả `M3` chưa từng thấy khi chọn tham số).
  3. **Cặp CNN `M1` & `M2` sau `+PP3`:**
     - **`M1_IP3 + PP3`** đạt Mean/Median Dice cao nhất trên `Test` (**`0.7206` / `0.8435`**), mạnh nhất ở `ISPY2` (`0.7843`) và `NACT` (`0.7732`).
     - **`M2_IP3 + PP3`** (*Attention U-Net 3D*) đạt hiệu suất cân bằng ấn tượng nhất: Mean Dice gần tương đương (`0.7160`), **nhẹ bằng 1/2 tham số** (`16.7M` vs `31.2M`), dẫn đầu về **`Mean HD95` (`22.21 mm`)** và **`p95 HD95` (`118.65 mm`)**, đồng thời vượt `M1` ở các nhóm khó (`DUKE`, `Bilateral MRI`, `Small`, `Multifocal`).

* **Cấu hình & Thành phần TỆ NHẤT:**
  1. **Đầu vào chỉ có `Post1` (`IP1`):** `Mean Dice = 0.6254`, `FP = 21.41/ca`, `HD95 = 88.99 mm` do không loại được mô mỡ/mô nền sáng sẵn trên T1.
  2. **Kiến trúc `M3` (`Swin UNETR 3D`):** Nặng nhất (`62.2M` params), suy luận chậm gấp ~2,5 lần (`84.4p` vs `34.0p` của `M2`), dừng sớm tại Epoch 75 và kém nhất trên `Test` (`Dice = 0.6685`, `HD95 = 30.83 mm`). *Nguyên nhân:* Mạng Transformer thiếu *inductive bias* không gian cục bộ khi huấn luyện từ đầu (*from scratch*) trên `1.003` ca 3D đa trung tâm với kích thước patch `96³`.
  3. **Phân nhóm khó nhất:** Dữ liệu `DUKE` (100% ảnh 2 vú, nhiều ca `3T`) và nhóm u nhỏ `small` ($\le 5.385,5\text{ mm}^3$).

---

### 5.4. Phân tích ưu & nhược điểm qua các ca Đúng / Sai tiêu biểu (`M2_IP3 + PP3` & `M1_IP3 + PP3`)

*(Chèn hình **`fig4_test_error_maps.png`**, **`fig7_pp3_scatter_raw_vs_pp3.png`** và **`fig8_dice0_failure_breakdown.png`**).*

#### A. Các ca dự đoán ĐÚNG & cải thiện xuất sắc

| Mã ca (`Split` / Mô hình) | Thể tích GT ($\text{mm}^3$) | `Raw (PP0)` Dice / HD95 | `+PP3` Dice / HD95 | Phân tích lý do dự đoán đúng |
| :--- | :---: | :---: | :---: | :--- |
| **`ISPY2_427321`** (`Test`, `M2`) | `94.618` | `0.9624` / `1.41 mm` | **`0.9624` / `1.41 mm`** | Khối u lớn, ngấm thuốc mạnh và đồng nhất trên kênh $C_2$, ranh giới giải phẫu rõ trên $C_1$; bản thân `M2` không sinh FP xa nên đạt gần như tuyệt đối. |
| **`DUKE_420`** (`Test`, `M2`) | `314.692` | `0.9332` / `111.47 mm` | **`0.9616` / `3.16 mm`** | Khối u chính rất rõ nhưng ảnh 2 vú sinh nhiễu xa ở tim/vú đối diện làm `HD95` thô vọt lên `111.5 mm`; `PP3` dọn sạch nhiễu xa, giảm `HD95` tới **97,2%**. |
| **`DUKE_470`** (`Test`, `M2`) | `6.472` | `0.3683` / `267.96 mm` | **`0.8020` / `8.60 mm`** | Ca cứu điểm điển hình: dự đoán thô có nhiều đốm FP lớn rải rác tới tận `268 mm`, nhưng tổng xác suất tích lũy $\sum \hat{P}(v)$ tại khối u thật lớn hơn từng đốm nhiễu $\to$ `PP3` giữ đúng khối u và nâng Dice thêm **`+0.4337`**. |
| **`ISPY2_934906`** (`Val`, `M2`, Đa ổ) | Đa ổ | `0.9400` *(PP2: `0.748`)* | **`0.9423`** | Minh họa hiệu quả của cơ chế bảo toàn đa ổ: `PP2 (LCC)` cắt mất ổ u vệ tinh thứ 2 (Dice còn `0.748`), trong khi `PP3` giữ đủ cả hai ổ thật (`0.9423`). *(Lưu ý: trên `val`, chỉ `2/65` ca đa ổ có `PP3` giữ được $\ge 2$ cụm trúng u thật).* |

#### B. Các ca dự đoán SAI / Thất bại điển hình (`Failure Analysis` — Xem `fig7` & `fig8`)

Bên cạnh `123` ca được cải thiện rõ ($\Delta\text{Dice} > +0.01$ trên `M2`), biểu đồ **`fig7`** và **`fig8`** phơi bày **mặt trái của `PP3`**: số ca có **`Dice = 0` trên `Test` tăng vọt sau hậu xử lý**:
- **`M1`:** `2 → 30` ca (`28` ca tụt từ `Dice > 0` về `0` do `PP3`).
- **`M2`:** `5 → 27` ca (`22` ca tụt về `0` do `PP3`). Trong `27` ca này có tới **`21/27` (77,8%) là ảnh 2 vú**, **`19/27` (70,4%) thuộc `DUKE`**, và **`17/27` (63,0%) là u nhỏ (`Small ≤ Q25`)**.
- **`M3`:** `3 → 42` ca.

**3 ca thất bại tiêu biểu trên `M2_IP3 + PP3` (`Test`):**

| Mã ca | Cohort / Kích thước | `Raw` Dice / HD95 | `+PP3` Dice / HD95 | Giải thích nguyên nhân thất bại |
| :--- | :---: | :---: | :---: | :--- |
| **`DUKE_718`** | `DUKE` / `22.932 mm³` (`Other`) | `0.5275` / `187.27 mm` | **`0.0000` / `166.92 mm`** | Trên ảnh 2 vú, mô tim/mạch máu hoặc vú đối diện ngấm thuốc tạo thành một cụm dương tính giả có $\sum \hat{P}(v)$ lớn hơn cụm khối u thật $\to$ `PP3` chọn nhầm cụm FP làm khối chính $C_1$ và loại bỏ toàn bộ nửa ngực chứa khối u thật. |
| **`ISPY2_877463`** | `ISPY2` / `26.941 mm³` (`Other`) | `0.4923` / `178.73 mm` | **`0.0000` / `181.23 mm`** | Khối u thật bắt thuốc không đồng nhất hoặc bị phân mảnh thành nhiều cụm rời, nên $\sum \hat{P}(v)$ của từng mảnh thua một cụm nhiễu nền lớn ở xa. |
| **`DUKE_615`** | `DUKE` / `2.412 mm³` (`Small`) | `0.4851` / `177.54 mm` | **`0.0000` / `70.10 mm`** | **Điểm yếu chí mạng ở u nhỏ:** Thể tích u thật chỉ ~2,4 cm³ (ít voxel) nên $\sum \hat{P}(v)$ rất nhỏ, dễ dàng bị đánh bại bởi một cụm mạch máu/BPE ở xa; đồng thời cửa sổ trượt `96³` thiếu ngữ cảnh giải phẫu toàn lồng ngực để phân biệt tim với vú. |

* **Tổng kết Hạn chế & Hướng phát triển:**
  1. *Giới hạn trường nhìn cục bộ của `patch_size = 96³`:* Chưa phân biệt tốt vùng tim/thành ngực với tổn thương vú khi cắt patch nhỏ. $\to$ *Hướng phát triển:* Huấn luyện với `patch_size = 128³+` và mạng `ResEncUNet3D + Deep Supervision`.
  2. *Tiêu chí $\arg\max \sum \hat{P}(v)$ của `PP3` dễ đảo chiều ở u nhỏ trên ảnh `bilateral`:* Khi $\sum p_i$ của nhiễu lớn hơn u nhỏ, `PP3` xóa nhầm u thật. $\to$ *Hướng phát triển:* Kết hợp mặt nạ giải phẫu vùng tuyến vú (*breast mask prior* loại tim/phổi trước khi chọn $C_1$) và cân nhắc *5-fold Ensemble* hoặc sử dụng thêm pha động học `Post2` để phân biệt mạch máu với u.

---

## Phần 6: Ý tưởng Demo khi thuyết trình

Đề xuất xây dựng một **Mini Web App tương tác (Streamlit hoặc Gradio)** chạy trực tiếp trên laptop (`RTX 4050 6 GB` hoặc CPU đọc sẵn dữ liệu suy luận để đảm bảo mượt mà trong 2–3 phút trình bày):

1. **Thanh bên trái — Kịch bản trình diễn nhanh (3 Preset Scenarios):**
   - **Preset 1 — Ca thành công cứu nhiễu xa (`DUKE_470` hoặc `DUKE_420`):** Cho xem ảnh 2 vú ở chế độ `PP0` đầy đốm nhiễu tim/vú đối diện, sau đó gạt nút bật `PP3` để thấy nhiễu biến mất tức thì (`HD95: 268.0 → 8.6 mm`).
   - **Preset 2 — Ca đa ổ bảo toàn vệ tinh (`ISPY2_934906`):** So sánh công tắc `PP2 (LCC)` vs `PP3`, minh họa ổ u thứ 2 được giữ lại chính xác.
   - **Preset 3 — Ca thất bại trung thực (`DUKE_718` hoặc `DUKE_615`):** Trình bày trực diện ca `PP3` chọn nhầm cụm FP ở vú đối diện/tim làm mất khối u thật, kết nối trực tiếp với slide Phân tích lỗi.
2. **Khu vực chính — Trình xem lát cắt 3D & Bề mặt 3D (*3D Slice & Mesh Viewer*):**
   - Thanh trượt duyệt lát cắt theo 3 mặt phẳng (**Axial / Coronal / Sagittal**).
   - 4 khung hình đồng bộ tọa độ:
     - **Khung 1:** Ảnh đầu vào $C_1 = Z(\text{Post1})$ và $C_2 = Z(\text{Post1}) - Z(\text{Pre})$.
     - **Khung 2:** Bản đồ xác suất 3D $\hat{\mathbf{P}}$ (colormap `inferno`, cho phép kéo thanh trượt ngưỡng $\tau$ trực tiếp).
     - **Khung 3:** Đối chiếu **`PP0 Raw`** vs **`PP3 Final`** kèm lớp phủ sai số (**Xanh lá = TP, Đỏ = FP, Vàng = FN**).
     - **Khung 4:** Dựng khối **3D Mesh (Plotly / Marching Cubes)** xoay 360° chồng Ground Truth và Prediction.
3. **Thẻ chỉ số trực tiếp (Live Metrics Card):** Hiển thị song song `Raw (PP0)` vs `+PP3` cho ca đang chọn: `Dice`, `HD95 (mm)`, `Số cụm FP`, `Thể tích dự đoán vs GT (mm³)`. *(Có thể thêm nút "Chạy suy luận trực tiếp (`M2_IP3`)" trên 1 ca mẫu để minh họa thời gian chạy thực tế trên GPU `RTX 4050`).*

---

## Phần 7: Tài liệu tham khảo

1. **Tập dữ liệu & Benchmark chính (MAMA-MIA):**
   - Garrucho, L., Kushibar, K., Reidel, C.-A., Joshi, S., Osuala, R., Tsirikoglou, A., et al. (2025). *A large-scale multicenter breast cancer DCE-MRI benchmark dataset with expert segmentations*. **Scientific Data**, 12, 453. DOI: `10.1038/s41597-025-04707-4`. (GitHub: `LidiaGarrucho/MAMA-MIA`).
2. **Thống kê dịch tễ học ung thư vú:**
   - Bray, F., Laversanne, M., Sung, H., Ferlay, J., Siegel, R. L., Soerjomataram, I., & Jemal, A. (2024). *Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries*. **CA: A Cancer Journal for Clinicians**, 74(3), 229–263. (WHO / IARC GLOBOCAN 2022).
3. **Kiến trúc `M1` — nnU-Net:**
   - Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*. **Nature Methods**, 18(2), 203–211.
4. **Kiến trúc `M2` — Attention U-Net:**
   - Oktay, O., Schlemper, J., Folgoc, L. L., Lee, M., Heinrich, M., Misawa, K., et al. (2018). *Attention U-Net: Learning Where to Look for the Pancreas*. **Medical Imaging with Deep Learning (MIDL)** / `arXiv:1804.03999`.
5. **Kiến trúc `M3` — Swin UNETR:**
   - Hatamizadeh, A., Nath, V., Tang, Y., Yang, D., Roth, H. R., & Xu, D. (2022). *Swin UNETR: Swin Transformers for Semantic Segmentation of Brain Tumors in MRI Images*. **International MICCAI Brainlesion Workshop**, LNCS 12962, pp. 272–284.
6. **Chuẩn mực độ đo đánh giá phân đoạn y sinh (`Metrics Reloaded`):**
   - Maier-Hein, L., Reinke, A., Godau, P., Tizabi, M. D., Buettner, F., Christodoulou, E., et al. (2024). *Metrics Reloaded: recommendations for image analysis validation*. **Nature Methods**, 21(2), 195–212.
7. **Nền tảng 3D U-Net & Hàm mất mát Dice Loss:**
   - Çiçek, Ö., Abdulkadir, A., Lienkamp, S. S., Brox, T., & Ronneberger, O. (2016). *3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation*. **MICCAI**, pp. 424–432.
   - Milletari, F., Navab, N., & Ahmadi, S.-A. (2016). *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*. **3DV**, pp. 565–571.
8. **Các bộ dữ liệu thành phần TCIA gốc trong MAMA-MIA:**
   - Saha, A., Harowicz, M. R., Grimm, L. J., Kim, C. E., Ghate, S. V., Walsh, R., & Mazurowski, M. A. (2018). *A machine learning approach to radiogenomics of breast cancer: a study of 922 subjects and 529 DCE-MRI features* (**Duke-Breast-Cancer-MRI**). *British Journal of Cancer*, 119(4), 508–516.
   - Newitt, D. C., Partridge, S. C., Zhang, Z., Gibbs, J., Chenevert, T., Rosen, M., et al. (2019–2021). **I-SPY 1 / I-SPY 2 / NACT** Breast MRI Collections, *The Cancer Imaging Archive (TCIA)*.

---

## Phụ lục: Danh mục Tài nguyên Hình ảnh & Biểu đồ (Visual Assets Map)

| Tệp hình ảnh | Nguồn lưu trữ | Nội dung & Cách dùng trên Slide |
| :--- | :--- | :--- |
| `fig1_input_physics.png` | Google Drive `CS406-IPA/outputs/figures/` | So sánh `Z(Pre)` \| `Z(Post1) [IP1]` \| `Z(Post1)−Z(Pre) [IP2]` \| `Expert Contour` + KDE cường độ $\to$ **Slide 5** |
| `fig2_pipeline_overview.png` | Google Drive `CS406-IPA/outputs/figures/` | Sơ đồ luồng xử lý End-to-End $\to$ **Slide 4** |
| `fig3_learning_curves_stage1_2.png` *(mới tạo)* | Local `presentation/figures/` & Drive `outputs/figures/` | Đường cong `train_dice`/`val_dice` Stage 1 (`IP1/IP2/IP3`) & Stage 2 (`M1/M2/M3`, đánh dấu `★` tại `best_epoch`) $\to$ **Slide 11** |
| `fig4_test_error_maps.png` | Google Drive `CS406-IPA/outputs/figures/` | Bản đồ sai số `TP/FP/FN` trên 4 ca đại diện của tập `Test` $\to$ **Slide 15** |
| `fig5_postprocessing_2d_3d.png` | Google Drive `CS406-IPA/outputs/figures/` | Cơ chế `PP0 → PP2 → PP3` trên 2D Heatmap & 3D Mesh (`bilateral` + đa ổ `ISPY2_934906`) $\to$ **Slide 7 & 15** |
| `fig6_subgroup_fairness.png` | Google Drive `CS406-IPA/outputs/figures/` | Boxplot/Violin ghép cặp `Raw vs +PP3` theo Cohort, Size, Focality, Bilateral, Subtype, Age $\to$ **Slide 13** |
| **`fig7_pp3_scatter_raw_vs_pp3.png`** *(mới tạo)* | Local `outputs/figures/` | Scatter `Raw Dice vs +PP3 Dice` (300 ca `Test` trên `M2` & `M1`), đánh dấu ca cứu điểm (`DUKE_470`, `DUKE_055`) vs ca tụt `Dice=0` (`DUKE_718`, `DUKE_615`) $\to$ **Slide 15** |
| **`fig8_dice0_failure_breakdown.png`** *(mới tạo)* | Local `outputs/figures/` | Bar chart số ca `Dice=0` (`M1/M2/M3`) + Phân rã 27 ca lỗi của `M2+PP3` theo Cohort (`DUKE 70.4%`) và Kích thước (`Small 63.0%`) $\to$ **Slide 15** |

### Gợi ý 2 hình đơn giản nên thiết kế trực tiếp trong PowerPoint/Canva:
1. **Slide 6:** Sơ đồ khối tối giản so sánh 3 kiến trúc `M1` (Skip nối thẳng) vs `M2` (Skip qua Attention Gate) vs `M3` (Encoder Swin Transformer 3D + Decoder CNN).
2. **Slide 8:** Biểu đồ tròn/thanh tóm tắt phân bố `1.480` ca (`ISPY2/DUKE/ISPY1/NACT`, `1.5T/3T`, `Train/Val/Test`).
