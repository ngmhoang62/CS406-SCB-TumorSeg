# SCB-TumorSeg · Đặc tả Pipeline từ ảnh gốc đến đánh giá cuối cùng

**Mục tiêu** · Phân đoạn u vú 3D từ toàn trường nhìn DCE-MRI trước điều trị. Dùng cùng bệnh nhân và giao thức đánh giá để đo riêng tác động của kênh ảnh, backbone và từng cải tiến.

[Xem infographic của plan](figures/scb_tumorseg_plan_infographic.png).

## 1. Đầu vào

| Dữ liệu | Vai trò |
| --- | --- |
| **Pre, Post1** | Hai pha dùng để tạo các kênh ảnh đầu vào. |
| **Post2 đến pha cuối** | Chỉ góp vào thống kê z-score của ca, không dùng làm kênh ảnh hay biến thể huấn luyện. |
| **Expert mask** | Nhãn train và tham chiếu đánh giá. Không dùng để chọn vùng ảnh ở validation/test. |
| **Metadata theo ca** | Đầu vào tùy chọn cho thí nghiệm điều kiện hóa. Ưu tiên khoảng thời gian Pre → Post1. |

## 2. Tiền xử lý và cấu hình ảnh

1. **RAS** · Chuẩn hóa hướng ảnh và mask, giữ tọa độ vật lý.
2. **Resample đẳng hướng 1 mm** · Đưa các pha và mask về lưới tham chiếu phủ toàn trường nhìn Post1. Nội suy tuyến tính cho ảnh, nearest-neighbor cho mask. Kiểm tra kích thước, spacing, origin và direction của Pre/Post1 trước khi trừ.
3. **Z-score chung theo ca** · Tính một cặp mean/std từ tất cả các pha, rồi áp cùng thống kê cho Pre và Post1.
4. **Tạo hai kênh** · `C1 = Z(Post1)` và `C2 = Z(Post1) − Z(Pre)`. Giữ dấu ảnh hiệu. Giữ toàn trường nhìn, không crop VOI, NLM, percentile clipping hay CEHS, bỏ qua hết những kỹ thuật tiền xử lý lặt vặt khác.

| Cấu hình | Tensor đầu vào |
| --- | --- |
| **IP1** | `[C1]` · 1 kênh Post1. |
| **IP2** | `[C2]` · 1 kênh ảnh hiệu Post1 − Pre. |
| **IP3 = IP1 + IP2** | `[C1, C2]` · 2 kênh ghép theo chiều kênh, giữ nguyên kích thước không gian. |

**Theo MAMA-MIA** · Resample 1 mm và z-score chung theo pha. Model gốc nhận một kênh mỗi mẫu. Khi train, tác giả dùng nhiều pha sau tiêm và ảnh hiệu làm biến thể. Khi validation, tác giả chỉ dùng Post1. Code công khai đã kiểm tra chưa cho thấy cách tác giả dựng và lấy mẫu các biến thể. [Paper MAMA-MIA](https://www.ub.edu/mama-mia/wp-content/uploads/2025/03/mamamia_dataset_paper.pdf)

**Nhóm tự chốt IP1, IP2 và IP3** · Mỗi run giữ đúng một cấu hình ảnh từ train đến validation/test. IP1 trùng loại ảnh Post1 mà paper dùng khi validation, còn dữ liệu train của IP1 luôn là Post1.

## 3. Mô hình và ý tưởng cải tiến

| Backbone | Vai trò |
| --- | --- |
| **M1 · nnU-Net v2 3D** | `3d_fullres`, `PlainConvUNet` sáu tầng theo cấu hình phát hành MAMA-MIA. Train lại trên split của nhóm. |
| **M2 · Attention U-Net 3D** | U-Net tích chập với attention gate ở các skip connection. |
| **M3 · Swin UNETR** | Encoder Swin Transformer và decoder tích chập. |

**Thứ tự thực nghiệm** · So IP1/IP2/IP3 trên M1 bằng validation. Giữ đầu vào đã chọn để so M1/M2/M3. Vòng nền tắt các module thăm dò. Thử từng cải tiến riêng, ưu tiên M1 + IP3 khi cần cả hai kênh.

| Giai đoạn | Model nhận gì và expert mask dùng ở đâu |
| --- | --- |
| **Train** | Tạo batch từ các patch 3D. Có thể ưu tiên một phần patch chứa u bằng expert mask và lấy thêm patch ngẫu nhiên để model học cả nền. Expert mask làm nhãn học. Nếu bật đầu phụ, tạo thêm nhãn biên từ mask. |
| **Validation** | Quét đủ trường nhìn bằng sliding window, ghép dự đoán các cửa sổ. Expert mask chỉ dùng để chấm. Dùng kết quả để chọn cấu hình và checkpoint. |
| **Test** | Khóa cấu hình và checkpoint đã chọn. Quét toàn trường nhìn và ghép cửa sổ như validation. Expert mask chỉ dùng để tính điểm cuối. |

**Patch và batch** · Patch là một khối không gian 3D được cắt từ một ca. Với IP3, mỗi patch chứa cả hai kênh ở cùng tọa độ. Batch là nhóm một hoặc nhiều patch model xử lý cùng lượt.

**Thông số để mở** · Không đặt sẵn kích thước patch, batch size, quy tắc hoặc tỷ lệ lấy patch chứa u và độ chồng lấn khi quét. Dùng cấu hình phát hành của tác giả làm mốc tham khảo, rồi hiệu chỉnh theo kích thước ảnh/u, VRAM và kết quả validation. **1 mm là khoảng cách giữa các voxel sau resample**, không phải kích thước patch.

### Các nhánh cải tiến để thử

| Ý tưởng | Vị trí và đối chứng |
| --- | --- |
| **Hai nhánh encoder cho IP3** | Cho Post1 và ảnh hiệu qua hai stem riêng. So **ghép ngay đầu vào → cộng feature maps → cộng với cổng theo vị trí**. Concat ở baseline vẫn cho lớp đầu học trọng số riêng cho mỗi kênh. |
| **Đầu phụ dự đoán biên u** | Hai đầu ra sau block decoder cuối. Đầu chính học mask, đầu phụ học dải biên từ expert mask **chỉ lúc train**. So bật/tắt đầu phụ bằng Dice và HD95. |
| **cSE 3D** | Gắn vào đầu ra một block decoder trung gian. Pool đặc trưng theo patch và học một hệ số cho mỗi feature channel. So bật/tắt, xem thêm u nhỏ. |
| **Ngữ cảnh toàn ảnh độ phân giải thấp** | Nhánh thô đọc toàn scan một lần, cung cấp đặc trưng tương ứng vị trí patch cho decoder. Quét đủ trường nhìn. Chỉ cân nhắc nếu lỗi dương tính giả ở xa u đáng kể. Thử patch lớn hơn trước và theo dõi bỏ sót u nhỏ, dương tính giả mỗi ca và thời gian chạy. |
| **Điều kiện hóa bằng metadata** | Tại một block encoder, so **chỉ ảnh / concat metadata vào feature map qua conv 1×1×1 / FiLM**. FiLM dùng MLP nhỏ sinh `γ, β`, áp `F′ = (1 + γ)F + β`. |

**Metadata ưu tiên** · Timing Pre → Post1 là số giây giữa hai pha, có **1.448/1.480 ca**. Chuẩn hóa theo train, điền giá trị trung tính kèm cờ thiếu, giữ cùng tập đánh giá. Báo theo cohort và thử xáo timing trong từng cohort. Ứng viên tiếp theo là **pixel spacing và độ dày lát cắt gốc**. **Subtype/HER2** chỉ xét khi thông tin bệnh học có sẵn lúc suy luận. Hãng máy/site dùng để phân tích nhóm. ER/PR, grade và mật độ vú có độ phủ lệch theo cohort. pCR thuộc giai đoạn sau điều trị.

### Phạm vi huấn luyện đã chốt (Scope Lock)
- **Khóa sổ huấn luyện ở 13 runs (`patch_size = 96³`):** Gồm 3 cấu hình đầu vào (`IP1/IP2/IP3` trên `M1`), 3 backbone (`M1/M2/M3` trên `IP3`), 7 biến thể cải tiến trên `M1 + IP3` (`dual-add`, `dual-gated`, `boundary`, `cse`, `meta-concat`, `meta-film`, `global-context`) và 1 đối chứng chế độ augmentation (`D0`).
- **Không huấn luyện bổ sung trong phạm vi đồ án này:** Không thêm backbone `M4` (`ResEncUNet3D + Deep Supervision`), không huấn luyện lại toàn bộ ở `patch_size = 128³` với augmentation nặng, không bổ sung pha động học thứ 3 (`Post2`), và không dùng Ensembling. Các hướng này được giữ lại cho mục **Thảo luận hạn chế & Hướng phát triển** trong báo cáo để đảm bảo tính đối chứng nhất quán của toàn bộ 13 runs đã thực nghiệm.

## 4. Suy luận toàn ảnh và Module Hậu xử lý (`Post-processing`)

### 4.1. Bản đồ xác suất và mask dự đoán thô
- **Suy luận toàn trường nhìn:** Quét toàn bộ thể tích trên lưới Post1 đẳng hướng `1×1×1 mm` (hướng RAS) bằng cửa sổ trượt chuẩn (`patch_size = 96³`, trọng số trộn Gaussian, `sw_overlap = 0.5`). Chỉ dùng đầu dự đoán chính khi suy luận; áp `sigmoid` tạo bản đồ xác suất `<CASE_ID>_prob.nii.gz` $\in [0, 1]^{D\times H\times W}$ và mask nhị phân thô `<CASE_ID>_mask.nii.gz` (`p >= 0.5`).
- **Không dùng Ensembling:** Mục tiêu của đồ án là khám phá bản chất biểu diễn đầu vào, kiến trúc mạng và cơ chế hậu xử lý có tính giải thích. Mỗi cấu hình được đánh giá độc lập từ một checkpoint đơn lẻ, không trộn xác suất nhiều mô hình để đẩy điểm hình thức.

### 4.2. Cơ sở giải phẫu và đặc trưng dữ liệu MAMA-MIA cho thiết kế hậu xử lý
Khảo sát trực tiếp trên tập `train + val` (`1.180` ca, không chạm tập `test`) kết hợp tài liệu MAMA-MIA Challenge chỉ ra ba đặc điểm vật lý quyết định:
1. **Dương tính giả ở xa khối u trên trường nhìn ngực hai bên (`bilateral_mri`):** Toàn bộ `DUKE` và một phần `ISPY2` thu nhận trường nhìn ngực hai bên, bao gồm tim, động mạch chủ/mạch máu ngực sau xương ức và mô tuyến vú đối diện — các cấu trúc cũng ngấm thuốc mạnh trên kênh `Post1 − Pre`. Chỉ một đốm dương tính giả vài chục voxel ở xa u gần như không làm đổi `Dice`, nhưng khiến `HD95` tăng vọt lên `>100 mm` (ngay cả nnU-Net gốc của tác giả MAMA-MIA đạt `Dice = 0.7620` vẫn có `HD95 = 37.41 mm`).
2. **Tỷ lệ ung thư vú đa ổ cao (`multifocal_cancer` chiếm ~38,6% số ca có nhãn trên `train + val`; thể tích u thật nhỏ nhất trên `val` ~`752 mm³`):** Quy tắc phổ biến chỉ giữ 1 thành phần liên thông lớn nhất (*Largest Connected Component — LCC*) khử sạch nhiễu xa để kéo `HD95` xuống sâu, nhưng có nguy cơ xóa nhầm các ổ u vệ tinh (*satellite/multifocal foci*) thực sự nằm cùng bên vú.
3. **Lõi hoại tử trung tâm (*necrotic core*) và viền thâm nhiễm mờ:** Các khối u lớn thường có vùng hoại tử trung tâm ít ngấm thuốc tạo lỗ rỗng bên trong mask dự đoán, trong khi rìa u thâm nhiễm có xác suất suy giảm dần.

### 4.3. Chuỗi hậu xử lý 3D đơn giản, giải thích được (chạy thuần CPU trên `*_prob.nii.gz`)
Module hậu xử lý (`src/postprocessing/`) nhận trực tiếp bản đồ xác suất `<CASE_ID>_prob.nii.gz` cùng `spacing = (1, 1, 1) mm` (trên lưới `1 mm`, số voxel tương đương thể tích vật lý $\text{mm}^3$), không tiêu tốn VRAM GPU và được thiết kế theo **4 bậc đối chứng (ablation)** rõ ràng:

| Bậc | Cấu hình | Quy tắc toán học & ý nghĩa vật lý |
| --- | --- | --- |
| **PP0** | **Raw Baseline** | Cắt ngưỡng cứng `p >= 0.5`, không lọc hình thái. Dùng làm mốc đối chứng gốc. |
| **PP1** | **Threshold / Hysteresis** | So sánh ngưỡng đơn tối ưu `τ` với **cắt ngưỡng trễ 3D (*Hysteresis Thresholding*, liên thông 26-lân cận)**: tạo hạt giống tự tin tại `p >= τ_high`, lan truyền giữ các voxel rìa nối liền hạt giống có `p >= τ_low` (`τ_low < τ_high`). Bảo toàn viền u thâm nhiễm mờ mà không nhận các đốm nền xác suất thấp đứng cô lập. |
| **PP2** | **LCC + 3D Fill Holes** | Chuẩn phổ thông của MAMA-MIA Challenge: giữ duy nhất thành phần liên thông chính $C_1$ có **tổng xác suất tích lũy $\sum_{i \in C} p_i$ lớn nhất** (ổn định hơn đếm voxel thuần túy vì tránh chọn nhầm dải nhiễu mạch máu/thành ngực loang rộng xác suất thấp thay cho ổ u đặc xác suất cao), sau đó lấp lỗ 3D (`binary_fill_holes`) điền đầy lõi u hoại tử. |
| **PP3** | **Multifocal-Aware Anatomical CC + 3D Fill Holes** | **Đề xuất chính:** Giữ khối chính $C_1$ (như `PP2`, ưu tiên cụm $\ge V_{\min}$, có cơ chế fallback giữ cụm $\sum p_i$ cao nhất nếu mọi cụm `< V_min` để tránh sinh dự đoán rỗng `HD95 = inf`). Chỉ giữ thêm ổ phụ $C_k$ khi thỏa **đồng thời 3 điều kiện giải phẫu**: (1) *Đủ thể tích tuyệt đối & tương đối:* $\text{Vol}(C_k) \ge V_{\text{sec}}$ (ví dụ `150–250 mm³`, an toàn dưới ngưỡng u nhỏ nhất `~752 mm³`) và $\text{Vol}(C_k) \ge \alpha \cdot \text{Vol}(C_1)$; (2) *Đủ độ tự tin ngấm thuốc:* $\max_{i \in C_k} p_i \ge \tau_{\text{peak}}$; (3) *Cùng vùng giải phẫu vú:* khoảng cách bề mặt tới $C_1$ không quá $R_{\max} \in [40, 60]\text{ mm}$ và không vượt qua mặt phẳng dọc giữa sang vú đối diện trên ảnh chụp hai vú. Cuối cùng áp `binary_fill_holes` 3D. |

**Quy tắc khóa tham số trên `validation`:** Toàn bộ lưới tham số (`τ` hoặc `(τ_low, τ_high)`, `V_min`, `V_sec`, `α`, `τ_peak`, `R_max`) chỉ được tìm và so sánh trên **177 ca `validation`**. Phương án được chọn phải cải thiện đồng thời `Dice` và `HD95`, giảm mạnh `fp_components_per_case` mà không làm tăng tỷ lệ dự đoán rỗng hay đánh mất `lesion_recall` trên nhóm ca đa ổ, sau đó khóa cứng vào `postprocessing_config.json` trước khi đánh giá tập `test`.

---

## 5. Giao thức Đánh giá trên tập `Test` (300 ca)

### 5.1. Nguyên tắc chống rò rỉ tập `Test` (`Zero Test Leakage`)
- Tập `test` (`300` ca: `91 DUKE`, `65 ISPY1`, `131 ISPY2`, `13 NACT`) **chỉ được chạy đúng một lượt chốt cuối** sau khi toàn bộ kiến trúc, checkpoint `best.pt` và `postprocessing_config.json` đã khóa hoàn toàn từ kết quả `validation`. Tuyệt đối không dùng kết quả `test` để quay lại chỉnh ngưỡng hay chọn lại biến thể.

### 5.2. Tổ hợp mô hình đưa vào chấm `Test`
Để trả lời trọn vẹn các câu hỏi nghiên cứu mà không chạy dư thừa:
1. **So sánh 3 Backbone trên đầu vào đã chọn (`IP3`):** `M1_IP3` (`PlainConvUNet` 6 tầng — đối chứng gốc), `M2_IP3` (`AttentionUNet3D` 5 tầng — backbone dẫn đầu validation), `M3_IP3` (`SwinUNETR3D`).
2. **Nhánh mở rộng trên `validation` (nếu có giá trị báo cáo rõ trên `HD95` hoặc độ ổn định):** Chỉ đưa thêm `D0` (`M1_IP3` với `case_before_crop`) hoặc `M1_IP3_boundary` sang `test` nếu kết quả chấm đầy đủ trên `validation` (`sw_overlap = 0.5`) cho thấy lợi thế có ý nghĩa trên `HD95` hoặc nhóm u nhỏ.
3. **Đo đóng góp độc lập của Post-processing (mỗi mô hình chỉ suy luận GPU 1 lần):** Áp dụng `PP_selected` (chạy thuần CPU) trực tiếp trên cùng thư mục `test/*_prob.nii.gz` của 3 backbone lõi (`M1_IP3`, `M2_IP3`, `M3_IP3`) để báo cáo song song **Trước hậu xử lý (`PP0 · Raw`)** và **Sau hậu xử lý (`+ PP_selected`)**.

### 5.3. Hệ chỉ số định lượng, kiểm định thống kê và phân tích phân nhóm
- **Chỉ số toàn cục:**
  - `Dice` (mean ± SD và median [IQR]).
  - `HD95 (mm)` trên tập ca hữu hạn (mean, median [IQR], p95) tách bạch rõ với **số ca `HD95 = inf`** và **tỷ lệ dự đoán rỗng (`empty_prediction_rate`)**.
  - Chỉ số cấp độ tổn thương từ `src/evaluation/reporting.py`: **số cụm dương tính giả trung bình/ca (`fp_components_per_case`)** và **độ nhạy phát hiện theo ổ u (`lesion_recall`)**.
- **Kiểm định thống kê ghép cặp theo bệnh nhân:**
  - Khoảng tin cậy `95% CI` của `ΔDice` bằng **cohort-stratified paired bootstrap (`2.000` lần lấy mẫu)** qua `scripts/compare_experiments.py`.
  - Kiểm định phi tham số ghép cặp **Wilcoxon signed-rank** cho cả `Dice` và `HD95` (do `HD95` có phân phối lệch phải mạnh khi xuất hiện nhiễu xa u).
- **Phân rã theo phân nhóm lâm sàng & kỹ thuật có độ phủ thực tế cao:**
  - *Theo trung tâm / cohort (100% độ phủ):* `DUKE`, `ISPY1`, `ISPY2`, `NACT`.
  - *Theo đặc điểm hình thái khối u:* Nhóm kích thước u (`small` $\le Q_{25}^{\text{train}}$ vs `other` theo `train_size_threshold.json`) và tính đa ổ (`unifocal` vs `multifocal_cancer`, độ phủ `91,8%`).
  - *Theo giao thức thu nhận ảnh (100% độ phủ):* Trường nhìn chụp (`bilateral_mri` 2 vú vs 1 vú), cường độ từ trường (`1.5T` vs `3T`), hãng máy (`GE`, `Philips`, `Siemens`).
  - *Theo phân nhóm sinh học & nhân khẩu (99,8–100% độ phủ):* `tumor_subtype` (`luminal`, `her2_pure`, `her2_enriched`, `triple_negative`) và nhóm tuổi (`age`). *(Lưu ý: không dùng `breast_density` làm trục phân nhóm chính vì trên bộ dữ liệu công khai 1.480 ca, biến này khuyết tới 96,4%, chỉ có ở một phần nhỏ cohort `DUKE`).*

---

## 6. Đặc tả Trực quan hóa (`Visualization` — 6 nhóm hình chuẩn báo cáo)

Hệ thống hình minh họa được chuẩn hóa thành 6 nhóm hình nối tiếp đúng mạch lập luận khoa học của đồ án:

1. **Hình 1 · Lý giải vật lý cấu hình đầu vào (`IP1` vs `IP2` vs `IP3`):**
   - Hiển thị 4 cột trên cùng lát cắt trục đi qua tâm u (kèm ô phóng đại vùng tổn thương) trên 2 ca đối lập (1 ca u đặc ranh giới rõ, 1 ca mô tuyến nền ngấm thuốc mạnh trên MRI hai vú): `Z(Pre)` | `Z(Post1) [IP1]` | `Z(Post1) − Z(Pre) [IP2, colormap phân kỳ]` | `Expert Contour`.
   - Kèm biểu đồ phân bố mật độ cường độ (KDE/Histogram) voxel trong u so với mô nền, chứng minh trực quan cách ảnh hiệu giữ dấu `IP2` triệt tiêu nền mỡ/mô sáng sẵn trên T1 và lý do ghép `IP3` tối ưu cả ngữ cảnh giải phẫu lẫn động học ngấm thuốc.
2. **Hình 2 · Sơ đồ kiến trúc & luồng Pipeline đầu-cuối:**
   - Sơ đồ 1 trang tổng hợp trọn chu trình: `DCE-MRI đa pha` → `Chuẩn hóa RAS + Lưới 1 mm + Z-score chung` → `Đầu vào IP3` → `Huấn luyện Patch 96³ & Suy luận Sliding-Window Gaussian` → `Module Post-processing 3D (CPU)` → `Đánh giá & Kiểm định thống kê`.
3. **Hình 3 · Đường cong học tập & Tổng hợp thực nghiệm Giai đoạn 1–3b:**
   - *Panel A:* Learning curves (`train_loss`, `val_dice`) của `IP1 / IP2 / IP3` trên `M1`.
   - *Panel B:* Learning curves của 3 backbone `M1_IP3 / M2_IP3 / M3_IP3` (đánh dấu `★` tại `best_epoch`).
   - *Panel C:* Biểu đồ thanh chênh lệch `Δ Val Dice` so với mốc đối chứng (`M1_IP3` và `D0`) cho toàn bộ 7 biến thể cải tiến trên `M1`, thể hiện trực quan kết quả đối chứng âm tính.
4. **Hình 4 · So sánh định tính bằng Bản đồ Sai số (`TP / FP / FN Error Maps`) trên tập `Test`:**
   - Chọn khách quan 4 ca từ tập `test`: (1) ca u kích thước trung bình/lớn điển hình, (2) ca u nhỏ ($\le Q_{25}^{\text{train}}$), (3) ca u đa ổ (*multifocal*) hoặc biên thâm nhiễm phức tạp, và (4) **1 ca thất bại điển hình (*failure case*)** để phân tích trung thực giới hạn mô hình.
   - Các cột: `Post1` | `Post1 − Pre` | `Expert GT` | `M1_IP3` | `M2_IP3 (Raw)` | `M2_IP3 (+ Post-processing)`, tô màu sai số chuẩn (**Xanh lá = TP**, **Đỏ = FP**, **Vàng/Xanh dương = FN**) kèm số đo `Dice` và `HD95 (mm)` ngay trên từng ô.
5. **Hình 5 · Minh họa trực quan cơ chế Post-processing (2D Heatmap & 3D Mesh):**
   - Đặt cạnh nhau trên 1 ca MRI hai vú có đốm nhiễu tim/vú đối diện và 1 ca u đa ổ: `Probability Map (inferno)` → `PP0 Raw Mask` (chỉ rõ đốm FP xa làm vọt `HD95`) → `PP2 LCC` vs `PP3 Multifocal-Aware Mask`, kết hợp ảnh dựng bề mặt 3D (*Marching Cubes*) chồng nhãn chuyên gia bán trong suốt với dự đoán.
6. **Hình 6 · Phân tích độ bền vững đa trung tâm & Công bằng phân nhóm (`Subgroup Robustness & Fairness`):**
   - Biểu đồ Boxplot / Violin ghép cặp **Raw vs. Post-processed** cho `Dice` và `HD95` theo 4 trục có độ phủ đầy đủ: **Cohort** (`DUKE`, `ISPY1`, `ISPY2`, `NACT`), **Hình thái u** (`Small vs Other`, `Unifocal vs Multifocal`), **Trường nhìn thu nhận** (`Bilateral vs Unilateral MRI`), và **Phân nhóm lâm sàng** (`Tumor Subtype`, nhóm `Age`).
