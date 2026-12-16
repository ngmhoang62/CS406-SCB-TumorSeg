# Tài nguyên Soạn Slide Thuyết trình (`presentation/`)

Thư mục này tổng hợp đầy đủ **nội dung học thuật, công thức toán học, sơ đồ, hình ảnh độ phân giải 300 DPI và bảng số liệu thực nghiệm** phục vụ cho việc soạn slide thuyết trình đồ án **`SCB-TumorSeg`** (dùng chung cho hai môn học: **Xử lý ảnh và ứng dụng — CS406** và **Nhập môn Thị giác máy tính**).

> **Phạm vi nội dung đã khóa cho slide:**
> - **Giai đoạn 1:** So sánh 3 cấu hình đầu vào trên `M1` (`IP1`, `IP2`, `IP3`) — đã bổ sung đầy đủ `Dice`, `HD95`, `FP/ca` trên `Val` (`sw_overlap = 0.5`).
> - **Giai đoạn 2:** Đối chứng 3 kiến trúc 3D trên đầu vào `IP3` (`M1: nnU-Net v2`, `M2: Attention U-Net 3D`, `M3: Swin UNETR 3D`).
> - **Giai đoạn 3:** Hậu xử lý hình thái giải phẫu 3D (`PP0 Raw` vs `PP3 Multifocal-Aware Anatomical CC + 3D Fill Holes`) trên `Val` và đánh giá chốt cuối trên `Test` (`300` ca), kèm kiểm định hình học mặt phẳng giữa (`x_mid`) và phân tích ca Đúng/Sai.
> - *(Đã lược bỏ các biến thể thăm dò ngoài phạm vi và các kiểm định giả thuyết thống kê để giữ mạch thuyết trình trực diện, gọn và nhất quán).*

---

## 1. Cấu trúc Thư mục `presentation/` (Đã đẩy đầy đủ lên GitHub)

```text
presentation/
├── README.md                                  # Tài liệu hướng dẫn cấu trúc & liên kết Google Drive
├── presentation_slide_content.md              # Kịch bản & nội dung chi tiết 17 slides (LaTeX + Mermaid + phân tích)
├── figures/                                   # 8 hình ảnh & biểu đồ báo cáo (PNG, 300 DPI)
│   ├── fig1_input_physics.png                 # Lý giải vật lý đầu vào IP1 / IP2 / IP3 & phân bố KDE cường độ
│   ├── fig2_pipeline_overview.png             # Sơ đồ quy trình End-to-End từ ảnh gốc tới đánh giá
│   ├── fig3_learning_curves_stage1_2.png      # Đường cong học tập Stage 1 (IP1..3) & Stage 2 (M1..3)
│   ├── fig4_test_error_maps.png               # Bản đồ sai số TP / FP / FN trên 4 ca đại diện của tập Test
│   ├── fig5_postprocessing_2d_3d.png          # Minh họa 2D Heatmap & 3D Mesh cơ chế PP0 -> PP2 -> PP3
│   ├── fig6_subgroup_fairness.png             # Phân tích độ bền vững theo Cohort, Size, Bilateral, Subtype, Age
│   ├── fig7_pp3_scatter_raw_vs_pp3.png        # Scatter Raw Dice vs +PP3 Dice (300 ca Test trên M2 & M1)
│   └── fig8_dice0_failure_breakdown.png       # Phân tích lỗi tăng ca Dice=0 sau PP3 (DUKE 70.4%, Small 63.0%)
└── tables/                                    # Toàn bộ bảng số liệu CSV / JSON đối chứng trực tiếp
    ├── stage1_val_input_comparison.csv        # Bảng tổng hợp Stage 1 (M1_IP1/IP2/IP3 trên Val, sw_overlap=0.5)
    ├── M1_IP1_val_metrics.csv                 # Chỉ số từng ca (177 ca Val) của M1_IP1
    ├── M1_IP2_val_metrics.csv                 # Chỉ số từng ca (177 ca Val) của M1_IP2
    ├── M1_IP3_val_metrics.csv                 # Chỉ số từng ca (177 ca Val) của M1_IP3
    ├── val_postprocessing_ablation.csv        # Bảng quét 18 cấu hình PP0..PP3 trên M2 và M1 (Val)
    ├── postprocessing_config.json             # Cấu hình PP3 (config_id=8) đã khóa tham số
    ├── table2_test_main.csv                   # Bảng kết quả chính trên 300 ca Test (M1/M2/M3: Raw vs +PP3)
    ├── table3_test_subgroups.csv              # Bảng phân tích phân nhóm chi tiết trên 300 ca Test
    ├── midline_geometry_audit.csv             # Kiểm định hình học mặt phẳng giữa x_mid từng ca (181 ca bilateral)
    └── midline_geometry_audit.json            # Tóm tắt kết quả kiểm định hình học mặt phẳng giữa (Val & Test)
```

---

## 2. Ánh xạ nhanh Tài nguyên cho 17 Slides

| Slide | Chủ đề | Nguồn nội dung & Hình / Bảng sử dụng |
| :---: | :--- | :--- |
| **1–3** | Bìa, Lý do, Phát biểu bài toán | `presentation_slide_content.md` (Phần 0, 1, 2) |
| **4** | Sơ đồ quy trình tổng thể | `figures/fig2_pipeline_overview.png` |
| **5** | Tiền xử lý (`RAS`, `1mm`, `Z-score`, `IP1/2/3`) | `figures/fig1_input_physics.png` |
| **6** | Kiến trúc 3 mô hình (`M1, M2, M3`) | `presentation_slide_content.md` (Mục 3.2) |
| **7** | Hậu xử lý 3D (`PP0` vs `PP3` & kiểm chứng `x_mid`) | `figures/fig5_postprocessing_2d_3d.png` + `tables/midline_geometry_audit.json` |
| **8–10** | Thiết lập thực nghiệm (Dữ liệu, Độ đo, Siêu tham số) | `presentation_slide_content.md` (Phần 4) + `tables/postprocessing_config.json` |
| **11** | Kết quả Stage 1 (`IP1/2/3`) & Stage 2 + Stage 3 (`Val`) | `tables/stage1_val_input_comparison.csv`, `tables/val_postprocessing_ablation.csv`, `figures/fig3_learning_curves_stage1_2.png` |
| **12** | Kết quả chính trên `Test` (300 ca) | `tables/table2_test_main.csv` |
| **13** | Kết quả phân nhóm trên `Test` | `tables/table3_test_subgroups.csv` + `figures/fig6_subgroup_fairness.png` |
| **14** | Đánh giá tổng hợp & Bối cảnh MAMA-MIA | `presentation_slide_content.md` (Mục 5.2 Bảng phụ 5 & Mục 5.3) |
| **15** | Phân tích Ca Đúng & Ca Sai tiêu biểu | `figures/fig4_test_error_maps.png`, `figures/fig7_pp3_scatter_raw_vs_pp3.png`, `figures/fig8_dice0_failure_breakdown.png` |
| **16–17** | Ý tưởng Demo & Tài liệu tham khảo | `presentation_slide_content.md` (Phần 6 & 7) |

---

## 3. Tài nguyên Dung lượng lớn trên Google Drive (Không đẩy lên GitHub)

Toàn bộ các tệp nặng (mặt nạ dự đoán 3D `*.nii.gz`, bản đồ xác suất `*_prob.nii.gz`, trọng số mô hình `best.pt`, dữ liệu thể tích `full_volume_v1.zip` phục vụ Demo trực tiếp) được lưu trữ đồng bộ trên thư mục Google Drive **`CS406-IPA/`**:

| Tài nguyên trên Google Drive | Nội dung & Vai trò phục vụ Slide / Demo | Liên kết Google Drive |
| :--- | :--- | :--- |
| **Thư mục gốc `CS406-IPA/`** | Toàn bộ kho lưu trữ dữ liệu, checkpoints, outputs và notebooks | [Mở `CS406-IPA/`](https://drive.google.com/drive/folders/1_R2FBnFZf3N0kXWirW1S9bpbid-Jt14M) |
| **Thư mục `presentation/` (Drive)** | Lưu gói tệp nặng phục vụ riêng cho phần trình bày mới bổ sung | [Mở `CS406-IPA/presentation/`](https://drive.google.com/drive/folders/1QFk6RuRM8IxkQFLCQBFIs-VpIGsO9T8G) |
| └─ `stage1_m1_ip1_ip2_val_masks.zip` (`2.12 MB`) | Toàn bộ 354 tệp `*_mask.nii.gz` (`val`) của `M1_IP1` và `M1_IP2` (để không đẩy file `.nii.gz` lên Git) | [Tải `stage1_m1_ip1_ip2_val_masks.zip`](https://drive.google.com/file/d/17Wk8a56Qwx5k9zK0GzyIvH_ilvb3gJEH/view) |
| **Thư mục `outputs/figures/`** | Đủ bộ hình 300 DPI (gồm cả `fig3_learning_curves_stage1_2.png`, `fig7`, `fig8` mới tạo) | [Mở `outputs/figures/`](https://drive.google.com/drive/folders/1C-HQI7tD0FW7AT5lQFglCvqp3ZEPSl-L) |
| └─ `fig3_learning_curves_stage1_2.png` | Đường cong học tập 2 panel Stage 1 & Stage 2 | [Xem `fig3_learning_curves_stage1_2.png`](https://drive.google.com/file/d/1V9-a_5Cg_2gqrY7Vr3IvYKdHcLl2ahD7/view) |
| └─ `fig7_pp3_scatter_raw_vs_pp3.png` | Biểu đồ Scatter `Raw Dice vs +PP3 Dice` (300 ca `Test`) | [Xem `fig7_pp3_scatter_raw_vs_pp3.png`](https://drive.google.com/file/d/1WFI4B0g8veN-8nXSw0moWVX_IjLP95_h/view) |
| └─ `fig8_dice0_failure_breakdown.png` | Biểu đồ phân rã lỗi `Dice = 0` sau `PP3` | [Xem `fig8_dice0_failure_breakdown.png`](https://drive.google.com/file/d/1iGlIc-ceGB494rmip_3A1g3p4Kkk-BFJ/view) |
| **Thư mục `outputs/analysis/`** | Các bảng tổng hợp & kết quả kiểm định hình học (`midline_geometry_audit.*`, `stage1_val_input_comparison.csv`) | [Mở `outputs/analysis/`](https://drive.google.com/drive/folders/1zTNEbQJkuRx4MZVByNKdl66RzuVM-2PI) |
| **Thư mục `outputs/phase4a_tva_artifacts/`** | Toàn bộ `2.862` masks (`42.8 MB`) và `1.431` bản đồ xác suất 3D `*_prob.nii.gz` (`47.08 GiB`) của `M1/M2/M3` (`val` & `test`) — dùng trực tiếp nếu làm Demo | [Mở `phase4a_tva_artifacts/`](https://drive.google.com/drive/folders/1ppvfyfpJqhRN-mqKnlyBhkeQ7N_LGDIg) |
| **Thư mục `outputs/baseline/`** | Toàn bộ checkpoints `best.pt` đã huấn luyện (`M1_IP1`, `M1_IP2`, `M1_IP3`, `M2_IP3`, `M3_IP3`, ...) | [Mở `outputs/baseline/`](https://drive.google.com/drive/folders/1jXth04B02v67v7OBkjJ6z0TtqGPSv59e) |
| **`full_volume_v1.zip` (`83.3 GB`)** | Trọn bộ `1.480` ca `.npz` tiền xử lý (`RAS, 1mm, Joint Z-score`) — nguồn cắt lát cho Demo | [Mở `full_volume_v1.zip`](https://drive.google.com/file/d/1xgasCBS1Ldwb9B1GYtGxctqKKqgYTVbH/view) |
