# SCB-TumorSeg — Plan triển khai chi tiết 5 nhánh cải tiến cho coding agent

**Ngày lập:** 29/11/2026.  
**Repo được đối chiếu:** [ngmhoang62/CS406-SCB-TumorSeg](https://github.com/ngmhoang62/CS406-SCB-TumorSeg).  
**Snapshot:** `main@fc64a831c09a8ca79083918682c411135a481910` — commit ngày 21/11/2026.  
**Plan gốc:** [scb_tumorseg_image_preprocessing_plan.md tại snapshot](https://github.com/ngmhoang62/CS406-SCB-TumorSeg/blob/fc64a831c09a8ca79083918682c411135a481910/docs/scb_tumorseg_image_preprocessing_plan.md).  
**Sản phẩm của tài liệu này:** đặc tả để agent code và kiểm chứng; chưa triển khai model, chưa train và chưa có kết quả thực nghiệm mới.

## 1. Phạm vi và quyết định đã chốt

Chỉ triển khai và đánh giá đúng 5 nhánh:

1. Hai nhánh encoder cho IP3: early concatenation → dual-add → dual-gated.
2. Đầu phụ dự đoán biên u ở decoder cuối.
3. cSE 3D tại một decoder block trung gian.
4. Ngữ cảnh toàn ảnh độ phân giải thấp, lấy đặc trưng đúng vị trí patch.
5. Điều kiện hóa bằng metadata: image-only → concat → FiLM, ưu tiên timing Pre → Post1.

Mỗi thí nghiệm chính bật **một nhánh** trên **M1 + IP3**. Plan không yêu cầu ghép đồng thời cả 5 nhánh, mở rộng sang M2/M3, đổi backbone, thêm kênh ảnh, đổi tiền xử lý hay thêm hậu xử lý. Những thay đổi về dataloader, checkpoint, inference, logging và test bên dưới chỉ phục vụ việc triển khai đúng 5 nhánh này.

### 1.1. Cách đáp ứng yêu cầu SOTA

Ưu tiên kỹ thuật có nguồn nghiên cứu trực tiếp, triển khai 3D đúng và so sánh có đối chứng. **cSE và FiLM là cơ chế nền tảng đã có từ trước; không thể gọi từng module là “SOTA mới nhất 2026”.** Một tổ hợp chưa train cũng chưa có cơ sở để gọi là SOTA trên MAMA-MIA.

| Nhánh | Kỹ thuật được chọn | Căn cứ và giới hạn |
| --- | --- | --- |
| Dual encoder | Encoder riêng theo biểu diễn ảnh, fusion nhiều mức bằng spatial softmax gate | Kế thừa mã đang có; là thiết kế cụ thể của repo. Không tuyên bố đây là một kiến trúc SOTA đã công bố. |
| Boundary | Auxiliary boundary supervision, dùng chung decoder cuối | Có căn cứ từ boundary-aware segmentation [R4]; phiên bản này giữ đầu biên chỉ phục vụ train. |
| cSE | Spatial squeeze + channel excitation, mở rộng sang tensor 3D | Đúng định nghĩa cSE [R2, R3], giữ nguyên loại module được yêu cầu. |
| Global context | Hai mức phân giải, toàn scan thô + patch chi tiết; fusion có căn chỉnh tọa độ | Kế thừa nguyên lý đa tỉ lệ [R5]; cách đọc toàn scan và lấy mẫu theo tọa độ dưới đây là đề xuất cho repo, không phải sao chép nguyên DeepMedic. |
| Metadata | Acquisition-time FiLM, zero-initialized residual affine modulation | Có nghiên cứu ISBI 2026 đúng bài toán breast DCE-MRI [R7], cùng căn cứ FiLM cho medical segmentation [R6]. |

Bài **nnU-Net Revisited, MICCAI 2024** nhấn mạnh giá trị của baseline mạnh và kiểm soát giao thức thay vì quy mọi cải thiện cho kiến trúc mới [R1]. Vì vậy giữ M1 hiện tại làm đối chứng xuyên suốt. Không thay M1 bằng mô hình khác để tạo thêm nhánh ngoài yêu cầu.

## 2. Kết quả khảo sát repo và phần cần kế thừa

Đã khảo sát cây repo gồm **339 file được checkout**, gồm code đang chạy, test, config, docs, code/notebook lịch sử trong `legacy/`, và mã tham khảo MAMA-MIA/nnU-Net. Phần quyết định triển khai nằm ở pipeline gốc; không lấy hợp đồng VOI cũ làm chuẩn. Dữ liệu nhị phân được dùng để xác nhận metadata là `data/raw/clinical_and_imaging_info.xlsx`; các ảnh minh họa và PDF lịch sử không phải đầu vào của đặc tả kiến trúc này.

### 2.1. Hiện trạng thực tế

| Thành phần | File hiện có | Hiện trạng và hành động |
| --- | --- | --- |
| M1 | `src/models/nnunet3d.py` | Wrapper `dynamic_network_architectures.PlainConvUNet`, không phải toàn bộ auto-planning/training framework nnU-Net v2. Kế thừa network và trainer của repo. |
| Dual encoder | `NNUNet3D`, `SpatialFusion3D` | Đã có `dual-add`, `dual-gated`; hai encoder độc lập đủ 6 mức và fusion ở tất cả mức, không chỉ hai stem. Audit và bổ sung kiểm chứng, tránh viết lại. |
| Boundary | `src/datasets/boundary.py`, `src/losses/boundary_aux.py`, `NNUNet3D` | Đã có nhãn biên toàn ảnh trước crop, loss và head cuối; train trả dict, eval trả tensor. Kế thừa. |
| Model factory | `src/models/factory.py` | `MODEL_VARIANTS` hiện gồm `baseline`, `dual-add`, `dual-gated`, `boundary`. Chưa có ba nhánh còn lại. |
| Dataset | `src/datasets/mama_mia.py` | Đọc NPZ toàn ảnh; train pad/crop rồi augment patch; val/test giữ toàn scan. Chỉ chuyển identifier/cohort/ảnh/nhãn vào batch. |
| Trainer | `src/engine/trainer.py` | Training gọi `model(image)`; chưa chuyển metadata/context vào model. Validation dùng `predict_logits`. |
| Inference | `src/engine/inference.py` | MONAI sliding window, Gaussian blend, ghép logits trên CPU. Chưa truyền tọa độ cửa sổ hoặc metadata. |
| CLI/checkpoint | `scripts/run_pipeline.py` | Đã tách run theo variant; lưu `run_config`, khóa data signature, cấu hình test và checkpoint hash. Cần mở rộng đồng bộ cho variant mới. |
| Metadata ingestion | `src/preprocessing/step1_ingestion.py` | `keep_cols` chưa giữ `acquisition_times`; cần sidecar join theo patient ID cho nhánh metadata. |
| FiLM lịch sử | `legacy/src/models/film.py` | Điều kiện hóa subtype nhiều tầng theo hợp đồng cũ. Chỉ tham khảo zero-init; không import trực tiếp, không mang subtype logic vào timing FiLM. |
| Test | `tests/test_baseline.py`, `tests/test_improvements.py` | Đã kiểm tra gradient hai encoder, fusion khởi tạo, biên không phát sinh do crop, train/resume/evaluate các variant cũ. Duy trì toàn bộ. |
| Mã tham khảo | `MAMA-MIA/`, `MAMA-MIA/nnUNet/` | Dùng để đối chiếu phương pháp; không sửa vendor code để thực hiện các nhánh mới. |

**Không suy diễn từ README rằng mọi nhánh đã được train.** Repo có implementation và test source, nhưng dữ liệu ảnh thật/checkpoint của các thí nghiệm mới không nằm trong checkout để xác nhận hiệu quả. Chưa chạy test PyTorch của repo trong quá trình lập plan vì môi trường khảo sát không có `torch`, `monai`, `dynamic-network-architectures` và `pytest`.

### 2.2. Metadata đã xác nhận từ file thật

Bảng Excel có 1.506 ca. Sau quy tắc lọc subtype hiện tại còn **1.480 ca**, khớp CSV split: **1.003 train / 177 validation / 300 test**. Giữ nguyên cohort và split này trong tất cả nhánh.

`acquisition_times` là chuỗi biểu diễn danh sách, ví dụ `[0, 584, 714, 846, 977]`. Sheet `legend` mô tả đây là chênh lệch thời gian so với pha pre-contrast, đơn vị **giây**. Không phải DICOM time-of-day dạng `HHMMSS`.

| Cohort | Số ca trong 1.480 ca | Timing Pre → Post1 hợp lệ | Thiếu/không hợp lệ |
| --- | ---: | ---: | ---: |
| ISPY2 | 980 | 960 | 20 |
| DUKE | 288 | 288 | 0 |
| ISPY1 | 166 | 154 | 12 |
| NACT | 46 | 46 | 0 |
| Tổng | 1.480 | 1.448 | 32 |

Không loại thêm 32 ca thiếu timing. Không tính coverage bằng toàn bộ 1.506 ca rồi áp nhầm cho split đang dùng.

## 3. Các bất biến cần giữ

### 3.1. Dữ liệu và giao thức

- Giữ `CONTRACT_VERSION = full_volume_v1` cho NPZ ảnh hiện tại; bổ sung context/metadata bằng sidecar và cấu hình phiên bản riêng.
- Giữ RAS, lưới Post1 đẳng hướng 1 mm, z-score chung theo tất cả pha trong ca.
- `C1 = Z(Post1)`; `C2 = Z(Post1) − Z(Pre)` có giữ dấu; IP3 luôn là `[C1, C2]`.
- Không dùng pha muộn như kênh mới. Chúng chỉ tiếp tục đóng góp vào thống kê chuẩn hóa như baseline.
- Train dùng patch; expert mask có thể hỗ trợ lấy patch dương. Val/test quét đủ trường nhìn; mask chỉ được đọc để chấm.
- Suy luận ca mới phải chạy khi NPZ không có `mask`; metadata có thể thiếu và được xử lý đúng hợp đồng.
- Đầu ra là logits chính `(B,1,D,H,W)`; sigmoid một lần khi tạo probability; threshold mặc định 0,5; giữ thông tin hình học khi xuất NIfTI.

### 3.2. Cấu hình đối chứng

Các giá trị dưới đây là **mặc định đang có**, không phải siêu tham số tối ưu đã được chứng minh:

| Thuộc tính | Giá trị hiện tại cần giữ trong vòng so sánh đầu |
| --- | --- |
| M1 features | `[32,64,128,256,320,320]` |
| Encoder | 6 mức, 2 convolution/block; InstanceNorm3d affine; LeakyReLU |
| Patch | `[96,96,96]` theo thứ tự D,H,W |
| Batch | 2 ca × 1 patch/ca theo config hiện tại |
| Lấy patch dương | 0,5 |
| Epoch / warmup | 120 / 5 |
| Optimizer | AdamW, LR `3e-4`, weight decay `1e-5` |
| Loss chính | `DiceBCELoss` hiện có, một head |
| AMP | bf16 trên CUDA có hỗ trợ; CPU dùng fp32 |
| Sliding window | Gaussian, overlap 0,5; `sw_batch_size=1` |
| Checkpoint | Best mean full-volume validation Dice |

Giữ patch, số optimizer step, sampling và effective patch batch như nhau. Nếu nhánh mới OOM, ghi nhận giới hạn và điều chỉnh cấu hình đối chứng tương ứng trước khi so sánh; không âm thầm giảm patch/batch riêng một nhánh. Không mở một nhánh tăng patch hoặc đổi optimizer trong plan này.

### 3.3. Bảng kích thước M1 để agent đặt module đúng

Với patch 96³ và cấu hình 6 mức mặc định:

| Tensor | Mức encoder tương ứng | Kênh | Không gian |
| --- | ---: | ---: | --- |
| `skip[0]` | L0 | 32 | 96³ |
| `skip[1]` | L1 | 64 | 48³ |
| `skip[2]` | L2 | 128 | 24³ |
| `skip[3]` | L3 | 256 | 12³ |
| `skip[4]` | L4 | 320 | 6³ |
| `skip[5]` | L5, bottleneck | 320 | 3³ |
| `decoder[0]` | lên L4 | 320 | 6³ |
| `decoder[1]` | lên L3 | 256 | 12³ |
| `decoder[2]` | lên L2 | 128 | 24³ |
| `decoder[3]` | lên L1 | 64 | 48³ |
| `decoder[4]` | lên L0 | 32 | 96³ |

Dùng index decoder từ bottleneck đi lên. Với model nhỏ trong test, suy ra số kênh từ cấu hình; không hardcode 128 hoặc index vượt số block.

## 4. Gói tích hợp chung cho 5 nhánh

Đây là hạ tầng cần thiết, không phải một nhánh cải tiến riêng.

### 4.1. Variant và cấu hình

Giữ các tên cũ và bổ sung `cse`, `global-context`, `meta-concat`, `meta-film`. `--variant` là nguồn xác định nhánh; YAML chứa tham số của nhánh đó. Một hàm duy nhất `resolve_improvement_spec(variant, cfg)` chuẩn hóa, validate và trả cấu hình cuối; factory, trainer, evaluate và infer phải dùng cùng kết quả.

Ví dụ phần **bổ sung** vào YAML, không phải một config độc lập có thể chạy ngay:

```yaml
improvements:
  cse:
    decoder_stage: 2
    reduction: 16
  global_context:
    max_input_dim: 128
    features: [16, 32, 64]
    decoder_stage: 2
    fusion: concat_projection
    align_corners: false
  metadata:
    feature_set: timing
    encoder_stage: 2
    hidden_dim: 64
    missing_policy: standardized_zero_with_flag
    dropout_probability: 0.0
```

Boundary tiếp tục nhận weight/radius hiện có. Nếu mở thêm YAML cho hai tham số này, argparse phải phân biệt “không truyền flag” với “truyền giá trị”; tránh default CLI tự ghi đè YAML. Giá trị resolved cuối cùng phải được lưu trong checkpoint.

Quy tắc validate:

1. Variant mới chỉ nhận `--model M1`; các thí nghiệm của plan này yêu cầu `--ip IP3` rõ ràng.
2. Một variant chỉ bật module thuộc nhánh đó. Không tự bật boundary khi chọn cSE, hoặc FiLM khi chọn global context.
3. Stage nằm trong phạm vi thực tế; reduction/hidden dimension dương; loss weight hữu hạn và không âm; giới hạn kích thước context hợp lệ.
4. Giá trị xung đột phải báo lỗi trước train. Không tự chuyển IP1/IP2 sang IP3.
5. Không dùng cấu hình `inherits:` chưa được hỗ trợ. Mỗi file trong `configs/experiments/` là một YAML đầy đủ được tạo từ default, gồm cả paths/training/inference.

### 4.2. API model đề xuất

```python
# Giữ đối số subtype cũ để không phá caller; không dùng nó làm metadata mới.
forward(x, subtype=None, *, metadata=None, context_features=None,
        patch_geometry=None, case_index=None)

# Chỉ nhánh global-context cần hàm này.
encode_context(global_image, global_valid_mask=None)
```

- Baseline/dual/cSE trả tensor logits cả khi train và eval.
- Boundary khi train trả `{"seg": logits, "boundary": edge_logits}`; khi eval chỉ trả logits chính.
- `metadata` là float tensor hữu hạn; không truyền chuỗi clinical chưa parse vào model.
- `context_features` và hình học gắn với batch hiện tại; không lưu hidden mutable “current case” trên model.
- Model cần context hoặc metadata mà caller thiếu dữ liệu phải áp đúng missing policy hoặc báo lỗi rõ ràng; không âm thầm bỏ nhánh đã train.

Việc truyền spec cần được nối tường minh qua các API hiện có:

| API hiện tại | Thay đổi cần thực hiện |
| --- | --- |
| `build_model(..., variant=...)` | Thêm keyword-only `improvement_spec=None`; không kỳ vọng `config=cfg["model"]` tự nhìn thấy block `cfg["improvements"]` ở root. |
| `build_loaders(...)` / dataset | Thêm options metadata/context từ resolved spec; giữ default của caller cũ. |
| `Trainer._epoch` | Chuẩn bị kwargs model từ batch; metadata đi cùng device patch; context encode một lần/step; val dùng cùng adapter với evaluate/infer. |
| `train` / `load_run` | Resolve hoặc đọc spec đã lưu, rồi truyền cho model, loader, criterion và inference; không chỉ thêm tên variant vào argparse. |
| `evaluate` / `infer` | Dựng sidecar transform/context input từ checkpoint; truyền kwargs đến `predict_logits`. |

### 4.3. Expose decoder feature đúng cách

Mã boundary hiện tự duyệt `transpconvs`, `stages`, `seg_layers[-1]`. Tách một helper tái sử dụng, ví dụ `_decode(skips, stage_transform=None)`, để boundary, cSE và context cùng đặt module vào đúng block.

Yêu cầu:

- Không dùng persistent forward hooks hoặc thuộc tính giữ activation từ lần forward trước.
- Không rename cây `network.encoder.*`, `network.decoder.*`, `subtraction_encoder.*`, `fusions.*`, `boundary_head.*` hiện có khi không cần thiết.
- Baseline tắt mọi module phải giữ numerical parity với đường `self.network(x)` khi nạp cùng weights.
- Decoder iterator phải khớp phiên bản `dynamic-network-architectures==0.3.1` đang pin. Có test xác nhận thay vì dựa vào API của bản mới hơn.

### 4.4. Checkpoint, resume và thư mục run

Mỗi run lưu thêm `improvement_spec`, phiên bản spec, source commit, seed, dependency versions, số tham số và data/sidecar hash. Dữ liệu lưu trong checkpoint phải là tensor hoặc Python primitives để tiếp tục dùng `torch.load(weights_only=True)`; không nhét object custom/dataclass hoặc NumPy object vào checkpoint.

- Giữ đường dẫn cũ `M1_IP3`, `M1_IP3_dual-add`, `M1_IP3_dual-gated`, `M1_IP3_boundary`.
- Nhánh mới dùng `M1_IP3_cse`, `M1_IP3_global-context`, `M1_IP3_meta-concat`, `M1_IP3_meta-film`.
- Các seed/hyperparameter khác nhau dùng `paths.outputs_dir` khác nhau, ví dụ `outputs/improvements/seed42/cse_r16/`. Không để hai config cùng ghi một thư mục run.
- `load_run` dựng model và preprocessing metadata/context từ checkpoint, không từ default YAML hiện tại.
- Resume khác stage, reduction, global size, metadata schema hoặc statistics phải bị từ chối.
- Checkpoint cũ không có `improvement_spec` được ánh xạ tường minh theo variant cũ và default lịch sử. Khi resume, normalize cấu hình cũ/mới để so sánh các default tương đương; vẫn từ chối khác biệt thực chất. Không “sửa” checkpoint cũ tại chỗ.
- Giữ kiểu trả về `load_run` hiện có nếu không cần đổi; nếu đổi phải cập nhật toàn bộ caller và test trong cùng commit.
- Evaluation lock bổ sung hash spec, hash sidecar/statistics khi dùng; vẫn giữ checkpoint hash, threshold, patch và overlap.

## 5. Nhánh A — Hai nhánh encoder cho IP3

### 5.1. Mục tiêu và đối chứng

Giả thuyết: Post1 giữ cấu trúc giải phẫu, subtraction nhấn mạnh biến đổi sau tiêm; xử lý riêng rồi fusion có thể giúp so với early concatenation. Hai kênh có liên hệ toán học, không phải hai modality độc lập; không mặc định dual encoder luôn tốt hơn.

| ID | Variant | Encoder | Fusion |
| --- | --- | --- | --- |
| A0 | `baseline` | Một encoder nhận 2 kênh | Early concatenation |
| A1 | `dual-add` | Hai encoder độc lập, mỗi encoder 1 kênh | `F_l = P_l + S_l` |
| A2 | `dual-gated` | Hai encoder như A1 | Spatial softmax weighting ở từng mức |

Giữ thiết kế **hai encoder đầy đủ** đang có; không gọi nhầm là chỉ tách stem. Cả 6 skip/bottleneck được fusion trước một decoder chung. Fusion không được feedback ngược vào nhánh encoder của mức kế tiếp trong thiết kế hiện tại.

### 5.2. Công thức và khởi tạo

Với `P_l,S_l ∈ R^(B×C_l×D_l×H_l×W_l)`:

```text
G_l = Conv3d(2*C_l, 2, kernel_size=1)(cat(P_l, S_l))
W_l = softmax(G_l, dim=modality)
F_l = W_l[:,0:1] * P_l + W_l[:,1:2] * S_l
```

Trọng số gate có shape `(B,2,D_l,H_l,W_l)`, dùng chung theo feature channel tại mỗi vị trí. Zero-init gate để hai trọng số ban đầu đều bằng 0,5. Softmax phải chạy trên trục 2 modality, không chạy trên trục không gian.

**Kiểm soát khác biệt biên độ:** A1 dùng tổng, A2 khởi tạo là trung bình. Khi phân tích A1/A2, phải nêu rõ khác biệt này. Nếu cần khẳng định lợi ích riêng của gate, chạy một đối chứng nội bộ A1-mean bằng `0.5*(P_l+S_l)` có cấu hình/hash riêng; đây chỉ là kiểm tra fusion trong cùng nhánh. Không đổi âm thầm định nghĩa `dual-add` cũ.

### 5.3. Công việc cho agent

1. Audit `SpatialFusion3D` và `NNUNet3D`: xác nhận channel order, hai cây parameters tách biệt và số mức khớp config.
2. Tái sử dụng factory và variant hiện tại; giữ đúng khởi tạo PlainConvUNet cho hai encoder.
3. Bổ sung logging số tham số, peak VRAM và thời gian train/infer. Dual encoder tăng capacity; không quy toàn bộ chênh lệch A0/A1 cho chất lượng fusion.
4. Cho phép đọc thống kê gate bằng diagnostic tách biệt trong evaluation/debug: mean, std, entropy từng mức; không giữ đồ thị autograd sau step.
5. Chạy gradient/integration test sẵn có và bổ sung case batch >1, input shape khác cấu hình chuẩn và checkpoint parity.

### 5.4. File và tiêu chí nghiệm thu

**Sửa có mục tiêu:** `src/models/nnunet3d.py`, `tests/test_improvements.py`, config thí nghiệm và logging dùng chung. Chỉ sửa factory/CLI nếu cần cho spec chuẩn hóa.

- [ ] Hai encoder không dùng chung parameter object.
- [ ] Output cùng kích thước patch; finite logits/loss/gradient.
- [ ] Gradient đi vào cả kênh ảnh, cả encoder và gate sau backward.
- [ ] Gate init cho output đúng `0.5*(P+S)`; tổng hai trọng số bằng 1 theo voxel.
- [ ] Gate khớp số mức encoder; không hardcode 6 trong test model nhỏ.
- [ ] IP1/IP2 bị từ chối khi chọn dual encoder.
- [ ] Train → resume → reload → sliding window → NIfTI export thành công.
- [ ] Dữ liệu và preprocessing signature không thay đổi bởi nhánh A.

## 6. Nhánh B — Đầu phụ dự đoán biên u

### 6.1. Thiết kế được giữ

Từ feature `F_final` của block decoder cuối:

```text
seg_logits      = Conv3d(C0, 1, 1)(F_final)   # head chính hiện có
boundary_logits = Conv3d(C0, 1, 1)(F_final)   # head phụ
L_total = DiceBCE(seg_logits, Y) + lambda_b * DiceBCE(boundary_logits, B)
```

Khởi điểm `lambda_b=0.2`, radius `r=1` theo implementation hiện tại. Head chính tiếp tục là `decoder.seg_layers[-1]`. Không đưa probability biên thành đầu vào khi infer; không dùng boundary target để tinh chỉnh prediction ở val/test.

### 6.2. Nhãn biên và ý nghĩa radius

Kế thừa:

```text
B = maximum_filter(Y, size=2*r+1, mode='nearest')
    != minimum_filter(Y, size=2*r+1, mode='nearest')
```

Đây là morphological gradient bằng **kernel lập phương**, có cả dải trong và ngoài mask. `r=1 voxel` trên lưới 1 mm **không đồng nghĩa** một shell Euclidean dày chính xác 1 mm. Ghi `boundary_definition=cubic_morph_gradient_v1` trong spec và giữ thống nhất giữa run.

Thứ tự bắt buộc: đọc expert mask toàn ảnh → tạo boundary toàn ảnh → pad/crop đồng bộ → flip/rotate đồng bộ → intensity transform chỉ cho ảnh. Không tạo boundary sau crop vì sẽ biến mặt cắt patch thành biên giả. Không tạo boundary khi `require_mask=False` hoặc khi inference.

### 6.3. Công việc cho agent

1. Kế thừa `boundary_from_mask`, `BoundaryAuxiliaryLoss` và `boundary_head`; không tạo implementation thứ hai.
2. Khi refactor decoder dùng chung, giữ head boundary chỉ được gọi trong training.
3. Tách log `train_seg_loss`, `train_boundary_loss`, `boundary_weight`, `train_total_loss`; tổng phải khớp loss dùng backward.
4. Giữ loss reduction ở float32 trong AMP; kiểm tra patch không có voxel biên vẫn finite.
5. Bổ sung nghiệm thu gradient head phụ và shared decoder, train/resume/checkpoint cũ.

### 6.4. Thí nghiệm và nghiệm thu

| ID | Cấu hình | Mục đích |
| --- | --- | --- |
| B0 | A0, không head phụ | Đối chứng chính |
| B1 | `boundary`, weight 0,2, r=1 | Cấu hình mặc định |
| B2 | Weight `{0.1,0.2,0.4}`, r=1 | Tuning nhỏ trong cùng nhánh bằng validation |
| B3 | r=2 với weight được chọn | Chỉ chạy nếu cần kiểm tra độ nhạy độ dày biên |

Weight 0 dùng cho test tính đúng loss, không cần tiêu tốn một full training run.

- [ ] Mask rỗng/toàn 1, u một voxel, u chạm mép scan đều có boundary đúng quy tắc.
- [ ] Patch nằm hoàn toàn trong u không sinh biên do mặt cắt crop.
- [ ] Boundary và mask khớp augmentation, kể cả khi pad ảnh nhỏ hơn patch.
- [ ] Khi weight 0, loss bằng loss segmentation với cùng logits.
- [ ] Head biên và decoder nhận gradient hữu hạn khi weight >0.
- [ ] `eval()` không thực thi boundary head và chỉ trả tensor chính.
- [ ] B0/B1 cùng evaluation protocol; ưu tiên xem HD95 kèm Dice.

## 7. Nhánh C — cSE 3D

### 7.1. Vị trí và module

Gắn **một cSE** sau output của `decoder[2]` ở M1 mặc định, trước khi feature đi tiếp sang decoder[3]. Tại patch 96³: `F ∈ R^(B×128×24×24×24)`.

```text
z = mean(F, dims=(D,H,W))                       # B,C
h = max(1, C // reduction)
s = sigmoid(Linear(h,C)(ReLU(Linear(C,h)(z))))  # B,C
F_out = F * s[...,None,None,None]
```

Dùng `AdaptiveAvgPool3d(1)`, hai Linear hoặc hai Conv3d 1×1×1 tương đương; reduction mặc định 16. Với C=128 và bias, module có 2.184 tham số. Pool trên **không gian của từng patch**, không pool theo batch và không quảng bá thành ngữ cảnh toàn scan.

Giữ đúng cSE thuần `F*s`. Không tự thêm residual factor `1+s`, spatial attention hoặc module attention khác. Sigmoid chuẩn không có khởi tạo identity chính xác tại gate=1; nếu zero-init projection cuối thì gate=0,5, không được viết test khẳng định đó là identity.

### 7.2. Công việc cho agent

1. Tạo `src/models/cse3d.py` với class `ChannelSE3D(channels, reduction=16)`.
2. Validate positive integer channels/reduction, xử lý `C<reduction` bằng `max(1,...)`.
3. Nối module vào decoder helper ở stage đã cấu hình; dùng kênh thực tế từ `features`.
4. Mở variant `cse` trong factory/CLI/spec; tắt dual, boundary, metadata và global context.
5. Giữ forward inference không có đối số bổ sung; hoạt động trực tiếp với sliding window hiện tại.
6. Thêm test trong `tests/test_cse3d.py`; bổ sung smoke integration cho variant.

### 7.3. Thí nghiệm và nghiệm thu

| ID | Cấu hình |
| --- | --- |
| C0 | A0 |
| C1 | Một cSE, decoder stage 2, reduction 16 |
| C2 | Reduction 8 so với 16, giữ nguyên stage |
| C3 | Stage 1 so với 2, giữ reduction đã chọn; chỉ chạy sau C1/C2 nếu cần |

Không quét mọi stage × mọi reduction cùng lúc. Kết quả cần báo nhóm u nhỏ vì global pooling trong patch có thể làm tín hiệu u nhỏ bị nền chi phối.

- [ ] Shape đầu ra bằng đầu vào cho batch >1 và kích thước không gian không đối xứng.
- [ ] Mỗi sample có gate riêng `(B,C,1,1,1)`; không cross-sample pooling.
- [ ] Gate hữu hạn trong [0,1], gradient đi qua squeeze/excitation và backbone.
- [ ] Module tắt trả baseline đúng cùng weights; module bật không bị kiểm thử nhầm là identity.
- [ ] C=1 và C<reduction chạy được; cấu hình stage không hợp lệ báo lỗi sớm.
- [ ] Reload checkpoint dựng đúng reduction/stage; infer không cần mask.

## 8. Nhánh D — Ngữ cảnh toàn ảnh độ phân giải thấp

### 8.1. Mục tiêu và điều kiện thực nghiệm

Giả thuyết: local patch thiếu thông tin toàn scan nên nhầm cấu trúc tăng quang ở xa u. Nhánh thô đọc **toàn trường nhìn của đúng ca**, sau đó cung cấp feature theo vị trí cho patch. Không dùng GT để chọn vùng hoặc bỏ cửa sổ.

Trước full training, dùng prediction validation của A0 để đo số false-positive component và lỗi u nhỏ. Dù chưa chứng minh lợi ích, agent vẫn triển khai module và test đầy đủ; quyết định có chạy thí nghiệm GPU dài hay không dựa trên lỗi quan sát được. Không thay đổi patch baseline để mở rộng thêm một nhánh khác.

### 8.2. Đường dữ liệu và encoder thô

1. Lấy IP3 toàn scan đã chuẩn hóa, shape `(2,D,H,W)`.
2. Tạo global image giữ tỉ lệ trường nhìn: `s=min(1,128/max(D,H,W))`, `N_low[a]=max(1,round(N[a]*s))`.
3. Resize trilinear, `align_corners=False`; không z-score lại global image.
4. Encoder thô 3 block, kênh `[16,32,64]`, strides `[1,2,2]`, Conv3d 3³ padding 1; norm GroupNorm với số group chia hết số kênh, SiLU. Đây là lựa chọn triển khai nhẹ cho nhánh context; không thay block M1.
5. Output spatial feature map `G` có 64 kênh. Để mỗi vị trí thực sự nhận thông tin toàn scan, lấy descriptor `z=masked_mean(G)` theo toàn extent hợp lệ, broadcast `z`, rồi dùng Conv3d 1×1×1 từ `cat(G,z)` 128 kênh về 64 kênh, tạo `G_context`. Chỉ đọc toàn scan bằng vài convolution cục bộ rồi crop feature chưa bảo đảm receptive field toàn ảnh; bước descriptor này là phần bắt buộc của nhánh context.
6. Lấy mẫu `G_context` theo vị trí và độ phân giải của `decoder[2]`, concat với local feature 128 kênh, rồi Conv3d 1×1×1 từ 192 về 128 kênh. Ghi lại geometry đầu vào và feature lattice; phần ngoài FOV không được góp vào descriptor.

Global resize có thể làm mờ u nhỏ. Nhánh chi tiết vẫn nhận IP3 gốc 1 mm và chịu loss segmentation đầy đủ. Không dùng một coarse tumor mask để hard-gate local output.

`max_input_dim=128` là giá trị khởi điểm để profile, không phải cam kết VRAM. Nếu kích thước trục quá nhỏ cho 2 lần downsample thì pad tối thiểu, giữ geometry và valid extent; test volume mỏng.

### 8.3. Hợp đồng batch

Nhánh này cần collate riêng để không nhân bản toàn scan theo số patch:

| Key | Shape/kiểu | Vai trò |
| --- | --- | --- |
| `image` | `(N_patch,2,Pd,Ph,Pw)` | Patch chi tiết |
| `mask` | `(N_patch,1,Pd,Ph,Pw)` | Nhãn patch chỉ cho train |
| `case_index` | `(N_patch,)`, int64 | Patch thuộc global image nào trong batch |
| `patch_start_zyx` | `(N_patch,3)` | Gốc patch trong lattice đã augmentation/pad |
| `patch_to_full` | `(N_patch,4,4)` | Affine từ patch voxel center sang full-volume voxel center |
| `global_images` | list tensor low-res theo ca | Một global image cho mỗi ca/augmentation, không cho mỗi patch |
| `global_geometry` | cấu trúc tensor/primitives theo ca | Full shape, low-res shape, padding và lattice transform |

Phiên bản đầu encode từng phần tử của `global_images` riêng để không pad các ca có extent khác nhau thành một batch; ghép loss của local patches ở bước sau. GroupNorm trên batch đã pad có thể bị padding làm lệch statistics dù descriptor dùng masked mean, nên chưa dùng đường tối ưu đó trong phiên bản đầu. Padding tối thiểu cho scan mỏng vẫn phải có valid mask và được test. Không tái sử dụng global feature giữa hai augmentation khác nhau chỉ vì cùng patient ID.

### 8.4. Căn chỉnh tọa độ — yêu cầu trọng yếu

Không chỉ resize global feature thành kích thước patch: cách đó lấy toàn ảnh làm context cho mọi patch và làm sai vị trí.

Quy ước:

- Array/tensor spatial axes: **z,y,x**. SimpleITK spacing/origin/direction dùng **x,y,z** và hệ tọa độ vật lý riêng của ITK; không trộn RAS/LPS.
- `grid_sample` nhận grid cuối theo **x,y,z**, kể cả tensor là D,H,W.
- Dùng voxel centers, một quy ước `align_corners=False` xuyên suốt; grid transform phải được test.

Chuỗi ánh xạ cho mỗi voxel của feature local:

```text
local decoder feature index
→ local input voxel center (theo stride/padding thực tế)
→ full-volume voxel center (crop start + flip/rotate/pad affine)
→ low-resolution image voxel center
→ global encoder feature index
→ normalized grid_sample coordinate
```

Ví dụ với resize trilinear `align_corners=False`, full index `u`, full length `N`, low length `n`:

```text
u_low = (u + 0.5) * n/N - 0.5
```

Với hai Conv3d stride 2, kernel 3, padding 1, feature center `j` ứng với low input center `4*j`; do đó `u_global_feature = u_low/4` trên lattice này. Nếu kiến trúc đổi thì suy ra offset/stride từ cấu hình, không áp công thức này máy móc.

Với feature length `M`, tọa độ chuẩn hóa cho `align_corners=False`:

```text
g = 2 * (u_global_feature + 0.5)/M - 1
```

Tương tự decoder[2] nằm trên lattice bước 4 của local input trong cấu hình mặc định. Phải xác nhận bằng test impulse/ramp qua network adapter; không giả định output `ceil(n/4)` có cùng normalized extent với ảnh gốc. `grid_sample(mode='bilinear')` trên input 5D thực hiện nội suy trilinear.

Sample ngoài FOV được mask/zero hợp lệ; không clamp âm thầm mọi voxel padding về mép ảnh. Global feature nên được lấy mẫu trực tiếp theo lưới stage đích để tránh một lần resize làm lệch tâm voxel.

### 8.5. Augmentation đồng bộ khi train

Dataloader hiện tại crop trước rồi augment patch; nhánh context cần đường transform có trace hình học:

1. Đọc full image/mask; giữ bản deterministic có thể cache.
2. Sample một transform flip/rotate chung cho ca trong lượt lấy mẫu; áp đồng bộ lên full image, mask và global input. Tọa độ và kích thước sau transform phải được cập nhật.
3. Sample một intensity scale chung cho local/global image trong ca; không đổi mask.
4. Tạo global image từ full image đã transform.
5. Pad/crop patches từ cùng full image, ghi start/affine; dùng mask để chọn positive patch chỉ trong train.
6. Collate theo ca và patch. Nếu một ca sinh nhiều patch, tất cả dùng cùng phiên bản full image đã augmentation của lượt đó.

Thêm cấu hình dữ liệu `training.spatial_transform_mode` với default `patch_after_crop` cho các run hiện tại và lựa chọn `case_before_crop` cho cả D0/D1. Để đối chứng công bằng, chạy D0 bằng chính dataloader/augmentation order này nhưng tắt context; so D0 với D1 để đo riêng context. Có thể báo thêm A0 như mốc lịch sử. Không chỉ đổi augmentation cho D1 rồi quy chênh lệch cho context.

### 8.6. Training và gradient

- Mỗi optimizer step encode mỗi global image duy nhất một lần; sample feature cho các patch qua `case_index`.
- Loss patch backpropagate qua `grid_sample` vào global encoder; **không detach context lúc train**.
- Tính loss chung trên patch batch rồi backward một lần; không backward nhiều lần lên cùng context graph sau khi graph bị giải phóng.
- Không cache feature train qua optimizer step vì trọng số global encoder thay đổi.
- Cache chỉ được dùng cho ảnh deterministic; các transform random và phép encode có trainable weights phải chạy sau cache.
- Ghi peak VRAM, GPU time/step, số lần encode context và CPU RAM cho ca lớn nhất trong pilot.

### 8.7. Sliding-window inference

Mở rộng `predict_logits(..., *, metadata=None, context_input=None, context_geometry=None)` bằng kwargs tùy chọn để giữ caller cũ.

1. `model.eval()` và `torch.inference_mode()`.
2. Encode toàn scan low-res đúng **một lần mỗi ca**; feature giữ trên device phù hợp trong thời gian quét ca đó.
3. Dùng MONAI `sliding_window_inference(..., with_coord=True)` với predictor nhận `(patch_data, patch_coord, ...)` [R8]. Trong mã MONAI 1.5.1 đã đối chiếu, `patch_coord` là danh sách slicing gồm batch/channel và các spatial slice; không phải một tensor `(N,3)` có sẵn.
4. Chuyển từng spatial slice thành patch origin, map đúng cho từng cửa sổ kể cả `sw_batch_size>1`.
5. Khi scan nhỏ hơn ROI, MONAI pad đối xứng; origin cửa sổ nằm trong ảnh đã pad. Trừ `pad_before` để về full-volume lattice, rồi mask phần ngoài FOV.
6. Predictor trả logits patch chính; giữ Gaussian stitching và output CPU như baseline.
7. Giải phóng context sau ca; không để state từ ca trước ảnh hưởng ca sau.

Nếu MONAI 1.4 được hỗ trợ theo requirements, kiểm tra signature/source của chính bản đó. Chọn và khóa một bản đã test, ví dụ 1.5.1 trong dải hiện tại, thay vì tự phát minh API hoặc tự upgrade vượt constraint.

### 8.8. File, test và thực nghiệm

**Tạo:** `src/models/global_context3d.py`, `src/datasets/context.py`, `src/engine/context_inference.py` nếu cần tách adapter, `tests/test_global_context.py`.  
**Sửa:** dataset/build_loaders, model/factory, trainer, predict_logits, CLI train/evaluate/infer, smoke và experiment config.

| ID | Cấu hình | Vai trò |
| --- | --- | --- |
| D0 | M1/IP3, context-aware dataloader nhưng không context | Đối chứng augmentation/data path |
| D1 | D0 + context max dim 128, fusion decoder[2] | Thí nghiệm chính |
| D2 | Context max dim 96 so với 128 | Chỉ tune kích thước nhánh thô trong cùng nhánh |

- [ ] Coordinate-ramp phantom có giá trị khác nhau theo z/y/x cho kết quả sample đúng; không đảo trục.
- [ ] Impulse/landmark ở góc, tâm, mép scan map đúng khi flip/rotate/crop/pad.
- [ ] Scan kích thước lẻ, không lập phương, mỏng và nhỏ hơn patch đều chạy được.
- [ ] Nhiều ca/step và nhiều patch/ca không lấy nhầm context; test giá trị định danh khác nhau cho từng ca.
- [ ] Số lần encode bằng số global image duy nhất/step và bằng 1/case khi infer.
- [ ] Global encoder, descriptor projection và fusion projection nhận gradient hữu hạn từ segmentation loss.
- [ ] Thay đổi vùng ảnh xa ngoài local receptive field có thể thay context tại patch qua descriptor; test bằng feature phantom có spatial features giữ cố định trong vùng patch.
- [ ] `sw_batch_size=1` và >1 cho output tương đương trong tolerance.
- [ ] Predictor phụ thuộc tọa độ/context dùng phantom cho kết quả ghép đúng; test chỉ trả local identity chưa đủ chứng minh căn chỉnh.
- [ ] Val/test/infer không đọc mask để tạo global image, coordinate transform hoặc chọn cửa sổ.
- [ ] NIfTI giữ shape và hình học; tắt context khôi phục baseline qua adapter.

## 9. Nhánh E — Điều kiện hóa bằng metadata

### 9.1. Đầu vào và thứ tự thực nghiệm

Thí nghiệm chính chỉ dùng timing, cùng một vị trí encoder, cùng patch và tập bệnh nhân:

| ID | Variant | Input metadata | Injection |
| --- | --- | --- | --- |
| E0 | `baseline` | Không | Image-only A0 |
| E1 | `meta-concat` | `[timing_z, timing_missing]` | Broadcast concat + Conv3d 1×1×1 |
| E2 | `meta-film` | Cùng E1 | MLP → γ,β → affine modulation |

Nghiên cứu ISBI 2026 [R7] cung cấp căn cứ trực tiếp cho acquisition-time FiLM trong breast DCE-MRI. Tuy nhiên nghiên cứu đó dùng lựa chọn kênh, split và preprocessing khác; plan này **chỉ tiếp thu cơ chế timing conditioning**, giữ IP3 hai kênh và pipeline hiện tại. Không dùng điểm số của paper như kết quả có thể đạt chắc chắn trên split 1.480 ca.

Trong nhánh này, pixel spacing/độ dày lát cắt gốc chỉ là ablation tiếp theo sau khi E0/E1/E2 hoàn tất. Không đưa subtype, HER2, pCR, site/manufacturer hoặc metadata khác thành input trong vòng triển khai này.

### 9.2. Sidecar thay vì sửa split manifest hiện tại

Vấn đề thực tế: `preprocessing_signature` chứa SHA-256 của `splits_metadata.csv`; nếu thêm timing trực tiếp vào CSV đó, toàn bộ dataset signature thay đổi và các baseline cũ sẽ không còn đối chiếu được như trước.

Giải pháp:

1. Tạo `scripts/prepare_conditioning_metadata.py` đọc Excel nguồn và CSV split hiện tại.
2. Join theo `patient_id` có kiểm tra uppercase/lowercase thống nhất, uniqueness và mapping 1–1. Không thay patient ID hoặc split đã khóa.
3. Xuất `data/metadata/conditioning_metadata_v1.csv` gồm `patient_id`, `pre_post1_seconds`, `timing_missing`; nếu chuẩn bị ablation geometry thì thêm các trường raw riêng có tên rõ ràng.
4. Xuất audit coverage theo cohort/split và source SHA-256; không ghi dữ liệu bệnh học thành feature.
5. Thêm đường dẫn sidecar dưới `paths.conditioning_metadata_csv` trong config thí nghiệm; `load_config` hiện resolve mọi giá trị trong `paths` thành path nên không đặt thông số số học ở đó.
6. NPZ và split CSV gốc giữ nguyên byte. Chỉ run metadata mới cần hash sidecar và metadata statistics trong checkpoint.

Dùng parser an toàn `ast.literal_eval`/JSON phù hợp; tuyệt đối không `eval()` chuỗi Excel. Validate list >=2 phần tử, các phần tử timing cần dùng hữu hạn, `t1-t0>0`, và ánh xạ entry 1 đúng pha `_0001`. Giá trị âm/NaN/lỗi parse được đánh missing, có reason trong audit. Không suy ra số giây từ index pha hoặc dùng trung bình cohort để giả làm timing thật.

### 9.3. Chuẩn hóa và missing data

Fit statistics duy nhất trên timing hợp lệ của **train**, rồi cố định cho val/test/infer:

```text
mu = mean(timing_train_observed)
sigma = max(population_std(timing_train_observed), epsilon)
observed: metadata = [(timing_seconds-mu)/sigma, 0]
missing:  metadata = [0, 1]
```

Đây là điền giá trị trung tính **trong không gian đã chuẩn hóa**, tương đương điền mean train trước z-score. Không nhầm với điền raw timing=0 rồi chuẩn hóa.

Lưu `metadata_stats.json` và bản copy primitives trong checkpoint: feature order, units, mu, sigma, epsilon, parser/schema version, train patient IDs hash, sidecar hash. Training fit một lần; resume/evaluate/infer không refit. Nếu train không có timing quan sát hợp lệ thì fail trước train.

Dataloader lấy metadata theo case rồi lặp đúng cho mọi patch của ca đó. Metadata float32 hữu hạn; missing flag là 0/1. Baseline không yêu cầu sidecar, không lọc ca theo coverage.

### 9.4. Vị trí và concat control

Chọn output **encoder L2**, sau block norm/nonlinearity và trước khi đưa feature sang L3. Với cấu hình mặc định: `C=128`, feature 24³. Đặc trưng đã điều kiện hóa phải đi cả vào skip L2 và encoder L3; nếu chỉ thay phần tử trong list skips sau khi encoder đã chạy xong thì không đạt injection “tại một block encoder” đã quy định.

Triển khai một encoder-stage traversal helper dùng các stage thực của `PlainConvEncoder`, có parity test khi không conditioning. Không dựa vào forward hook.

Concat:

```text
M = broadcast(metadata, B,2,D_l,H_l,W_l)
F_out = Conv3d(C+2,C,1)(concat(F,M))
```

Khởi tạo projection theo `[I_C | 0]`, bias=0, để `F_out=F` chính xác lúc bắt đầu. Tên feature và thứ tự 2 cột phải nằm trong schema. Không thêm activation/norm riêng sau projection làm mất identity hoặc thay đổi control.

### 9.5. FiLM

```text
h = SiLU(Linear(2,64)(metadata))
[gamma,beta] = Linear(64,2*C)(h)
F_out = (1+gamma[...,None,None,None])*F + beta[...,None,None,None]
```

- Zero-init Linear cuối, kể cả bias → identity chính xác lúc khởi tạo.
- Không dùng BatchNorm cho vector metadata; không pool metadata giữa các sample.
- Áp sau normalization của encoder block; không đặt ngay trước một InstanceNorm có thể xóa phần scale/shift cần học.
- Default metadata dropout=0 để phép so E1/E2 rõ ràng. Chỉ nếu thử robustness trong cùng nhánh, dùng cùng dropout policy cho E1/E2 và ghi vào spec.
- Nếu dropout được bật, thay cả vector của ca thành biểu diễn missing `[0,1]`; không dropout độc lập theo patch của cùng ca.
- Tại zero-init, gradient vào lớp MLP đầu có thể bằng 0 ở step đầu; lớp projection cuối phải nhận gradient. Sau optimizer step, kiểm tra gradient vào toàn MLP. Không viết test sai yêu cầu mọi lớp nonzero ngay backward đầu.

Thiếu timing thật vẫn là input `[0,1]` hợp lệ và có thể học một missing pattern; không đồng nghĩa FiLM phải identity sau train cho các ca này. Nếu muốn identity cưỡng bức khi thiếu, đó là một ablation khác trong nhánh và phải ghi rõ, không đổi ngầm default.

### 9.6. Inference metadata

Mở rộng CLI cho ca mới, ví dụ `infer ... --metadata-json path/to/case_metadata.json`. Định dạng JSON tối thiểu:

```json
{"pre_post1_seconds": 185.0}
```

- Khi evaluate, join sidecar của đúng bệnh nhân rồi dùng statistics từ checkpoint.
- Khi infer ca mới, nhận raw seconds từ JSON; không cần training CSV hay expert mask.
- Khi không cung cấp metadata JSON, dùng missing policy đã train, ghi trạng thái missing vào inference record.
- Nếu JSON có raw seconds và missing flag xung đột hoặc sai đơn vị/schema, báo lỗi; không tự đoán.
- Predictor sliding window expand metadata từ `(1,K)` thành `(N_windows,K)` cho mỗi window batch; tất cả cửa sổ cùng ca dùng cùng metadata.
- Với model image-only, không để metadata từ một lần gọi trước làm ảnh hưởng prediction.

### 9.7. Chẩn đoán shortcut và thực nghiệm

Sau khi khóa E1/E2 bằng validation:

1. Chấm metadata thật trên tất cả ca.
2. Chấm **cùng checkpoint** với timing được xáo trong từng cohort của split đang chấm, chỉ xáo giữa ca có timing; giữ missing flag và missing rate. Đây là diagnostic, không train một model mới.
3. Lặp 20 permutation seeds cố định và báo độ thay đổi Dice/HD95 so với metadata thật; không dùng test permutation để chọn model.
4. Chấm tất cả timing ở missing representation như stress test; đánh dấu đây là điều kiện thiếu metadata, không phải đối chứng image-only được train riêng.
5. Báo theo cohort và observed/missing; nhóm missing chỉ có 32 ca tổng nên luôn kèm n và không suy diễn quá mức.

Timing có phân bố khác nhau theo cohort; permutation giúp kiểm tra model có dùng thông tin trong cohort hay chủ yếu nhận diện protocol/cohort. Không coi việc giảm điểm khi xáo là bằng chứng quan hệ nhân quả.

Sau E0/E1/E2, nếu cần ablation acquisition geometry trong đúng nhánh metadata, dùng `timing + pixel_spacing_x/y + slice_thickness_original`, mỗi biến kèm missing flag và statistics train-only. Phân biệt `slice_thickness` với spacing giữa tâm lát cắt; không thay bằng giá trị 1 mm sau resample. Không đưa ablation này vào tiêu chí hoàn thành tối thiểu của coding agent.

### 9.8. File và nghiệm thu

**Tạo:** `src/datasets/metadata.py`, `src/models/metadata_conditioning.py`, `scripts/prepare_conditioning_metadata.py`, `tests/test_metadata_conditioning.py`.  
**Sửa:** encoder traversal/model, dataset/build_loaders, trainer, inference adapter, CLI/factory và checkpoint spec.

- [ ] Parser đúng list seconds thật; xử lý null, malformed, list ngắn, NaN/inf, timing không dương.
- [ ] Sidecar giữ đúng 1.480 patient IDs và split cũ; coverage ban đầu tái lập 1.448/1.480.
- [ ] Thay timing val/test không làm thay mu/sigma train; test này bắt buộc.
- [ ] Metadata train chỉ dựa allowlist; `pcr`, subtype và thông tin bệnh học không lọt vào tensor.
- [ ] Mọi patch của ca lấy đúng metadata; batch nhiều ca không bị broadcast nhầm.
- [ ] Concat và FiLM identity khi khởi tạo với cùng backbone weights.
- [ ] Output L2 được truyền đến L3; test không chỉ kiểm tra skip L2 thay đổi.
- [ ] Sau bước cập nhật, thay timing thực sự có thể thay output; đường gradient hoạt động.
- [ ] Inference không có mask/metadata JSON vẫn chạy theo missing policy.
- [ ] Window batch >1 giữ metadata đúng; reload không refit statistics.
- [ ] Sửa sidecar/statistics hoặc feature order gây lỗi resume/evaluate phù hợp.

## 10. Giao thức thực nghiệm và tiêu chí giữ/bỏ nhánh

### 10.1. Trình tự chạy

1. Hoàn tất unit/integration test trên model nhỏ và dữ liệu synthetic.
2. Pilot dữ liệu thật: 8–12 ca train và 4–8 ca validation đại diện 4 cohort, ưu tiên scan lớn, scan mỏng và u nhỏ; không lấy ca test làm pilot.
3. Tái lập A0 full-volume baseline trên cùng cấu hình trước khi so nhánh mới.
4. Vòng sàng lọc seed 42: A1/A2, B1, C1, D0/D1, E1/E2. Chạy từng nhánh độc lập.
5. Tuning giới hạn trong từng nhánh như các bảng trên, chỉ dùng validation; ghi tất cả run, không chỉ run tốt nhất.
6. Với mỗi cấu hình được chọn để xác nhận, chạy thêm seed 43 và 44, kèm baseline phù hợp ở cùng seed. Không chọn “best seed” để báo cáo.
7. Khóa config/checkpoint/statistics và danh sách run trước khi chấm test 300 ca.

Không yêu cầu huấn luyện đủ toàn bộ grid tùy chọn mới được coi là code xong. Cấu hình mặc định của từng nhánh phải chạy được end-to-end; quyết định tiêu tốn GPU cho tuning là bước thực nghiệm sau triển khai.

### 10.2. Metrics chính và chẩn đoán đúng nhánh

| Metric | Định nghĩa/điều kiện |
| --- | --- |
| Dice | Mean theo ca trên full volume; không average theo patch |
| HD95 | Giữ implementation symmetric hiện tại: max của hai directed 95th percentile; đơn vị mm |
| Empty masks | Cả hai rỗng: Dice=1, HD95=0; chỉ một rỗng: Dice=0, HD95=inf |
| Theo cohort | n, Dice, HD95 và tỷ lệ prediction rỗng trên ca có GT |
| U nhỏ | Tách theo thể tích GT của ca, ngưỡng nhỏ = quartile 25% thể tích GT train; lưu ngưỡng trước chấm val/test |
| FP components/case | Thành phần prediction 26-connected không giao GT component nào, cùng threshold 0,5; không xóa component khỏi output |
| Lesion recall | Tỷ lệ GT component có ít nhất một voxel prediction giao; ghi rõ đây là overlap criterion đơn giản, không phải tiêu chuẩn lâm sàng |
| Chi phí | Parameters, peak train/infer VRAM, median/p95 inference time/case, CPU RAM pilot |

FP/lesion metrics chỉ để phân tích cSE/context và lỗi u nhỏ, không dùng để thêm hậu xử lý. Không lọc component nhỏ để làm đẹp số. Nếu MAMA-MIA annotation chỉ đánh dấu u chính, component prediction ngoài GT có thể không đại diện một tổn thương lành được xác nhận; mô tả đúng là FP so với nhãn đánh giá.

**HD95 có inf:** không dùng `dropna` hoặc bỏ các ca thất bại để lấy trung bình đẹp hơn. Báo số ca inf và mean extended-real; nếu có inf thì mean là inf. Có thể báo thêm median/p95 trên tập finite nhưng phải kèm coverage rõ ràng. Không bootstrap HD95 chứa inf như dữ liệu hữu hạn mà không nêu quy tắc.

### 10.3. So sánh và quyết định

- Dùng paired per-case delta Dice; bootstrap 2.000 lần ở mức bệnh nhân, stratify theo cohort để giữ cơ cấu ca; báo CI 95%.
- Với nhiều seed, báo mean±SD của metric theo seed; không coi 3×300 prediction là 900 bệnh nhân độc lập. Bootstrap bệnh nhân riêng từng seed hoặc dùng hierarchical bootstrap được mô tả rõ.
- A2 so với A0 và A1; B1/C1/E1/E2 so A0; D1 so D0. Nếu dùng A1-mean, ghi riêng để giải thích scale effect.
- Giữ nhánh khi lợi ích validation lặp lại qua seed, không đánh đổi nghiêm trọng HD95/u nhỏ và chi phí phù hợp. Không đặt trước một mức Dice tuyệt đối rồi khẳng định sẽ đạt.
- Quyết định cuối chỉ dựa validation; test để báo cáo cấu hình đã khóa. Nếu chỉ số không tăng, ghi kết quả âm và giữ baseline, không tự thêm kỹ thuật khác ngoài scope.

### 10.4. Artifact kết quả cần xuất khi agent triển khai

Giữ output NIfTI và CSV hiện tại, bổ sung:

| File | Nội dung |
| --- | --- |
| `resolved_experiment.json` | Model/IP/variant/spec/seed/commit/dependencies/data hash |
| `history.csv` | Train loss thành phần, validation Dice, epoch/LR |
| `resource_profile.json` | Parameters, device, peak VRAM/RAM, latency pilot |
| `<split>/metrics.csv` | Per-case metrics, cohort, empty flags, GT volume group |
| `<split>/metrics_by_cohort.csv` | Bảng nhóm có n và số HD95 inf |
| `<split>/evaluation_config.json` | Lock checkpoint/spec/threshold/window/metadata/context |
| `metadata_stats.json` | Chỉ run metadata; train-only statistics và schema |
| `comparison.csv` | Delta theo ca ghép bằng patient ID giữa run đối chứng và variant |

Không ghi điểm synthetic như kết quả dữ liệu thật. Không ghi benchmark của tác giả MAMA-MIA là điểm baseline đã tái lập của nhóm.

## 11. Chia công việc để giao coding agent

Các gói dưới đây có thể giao lần lượt cho một agent hoặc cho nhiều agent trong những phiên làm việc sau; tài liệu này không yêu cầu phải dùng agent song song. Nhiệm vụ sửa chung cần hợp nhất trước khi mở rộng các nhánh để tránh xung đột API.

| Gói | Phạm vi | Phụ thuộc | Bằng chứng hoàn thành |
| --- | --- | --- | --- |
| P0 | Chuẩn hóa improvement spec; decoder/encoder traversal; checkpoint compatibility | Không | Baseline parity; checkpoint cũ load; full test cũ pass |
| P1 | Audit và hoàn thiện A dual encoder | P0 | Gradient, gate, resume/inference tests; config A1/A2 |
| P2 | Hoàn thiện B boundary và loss logging | P0 | Boundary regression, train-only head, integration |
| P3 | C cSE 3D | P0 | Module + stage integration + smoke |
| P4 | Metadata sidecar, parser, train-only statistics | P0 | Coverage audit, leakage tests, immutable split/NPZ |
| P5 | E concat/FiLM + CLI metadata inference | P4 | Identity/gradient, stage propagation, missing/window tests |
| P6 | D context data geometry/augmentation/collate | P0 | Phantom coordinate/augmentation/multi-case tests |
| P7 | D encoder/fusion/inference cache | P6 | Gradient vào global encoder, once-per-case, export |
| P8 | Tích hợp smoke, configs, metrics và hướng dẫn chạy 5 nhánh | P1/P2/P3/P5/P7 | End-to-end synthetic mỗi variant; backward compatibility |

### 11.1. Prompt chung cho agent

```text
Đọc docs/scb_tumorseg_image_preprocessing_plan.md và plan 5 nhánh này.
Kiểm tra HEAD so với snapshot fc64a831c09a8ca79083918682c411135a481910;
nếu code đã thay đổi, đối chiếu lại API trước khi sửa, không ghi đè code mới.

Chỉ thực hiện gói P<...> được giao. Chỉ phát triển các cơ chế thuộc 5 nhánh
đã giới hạn; không thêm backbone, preprocessing, input channel hoặc postprocess.
Kế thừa code dual/boundary đang tồn tại. Giữ baseline và checkpoint cũ chạy được.

Trước khi sửa, liệt kê file sẽ tác động và acceptance tests liên quan.
Thực hiện code + config + test cần thiết; chạy checks phù hợp.
Chưa chạy full training trên MRI thật nếu nhiệm vụ không yêu cầu.

Khi bàn giao: nêu API/file đã đổi, lệnh đã chạy và kết quả thật,
những điều chưa kiểm chứng và lỗi/giới hạn còn lại.
Không tuyên bố tăng accuracy hoặc SOTA khi chưa có thực nghiệm đối chứng.
```

### 11.2. Yêu cầu bổ sung theo gói

- **P0:** không bật module mới khi chạy baseline; tránh refactor diện rộng. Có test so decoder helper với `network(x)` và encoder traversal với `encoder(x)` trên cùng weights.
- **P1/P2:** bắt đầu từ `tests/test_improvements.py`; không đánh dấu code có sẵn thành tính năng mới viết lại.
- **P3:** viết cSE thuần và một stage duy nhất; không đổi định nghĩa thành spatial/channel attention khác.
- **P4/P5:** không sửa byte split CSV; không dùng subtype từ legacy; metadata phải vào model cả train/evaluate/infer.
- **P6/P7:** coordinate phantom và augmentation consistency là gate nghiệm thu bắt buộc trước pilot GPU; không chấp nhận chỉ shape test.
- **P8:** rà mọi nơi đang dùng `variant == 'boundary'`, mọi caller `build_model`, `build_loaders`, `predict_logits`, `load_run`; đảm bảo các nhánh mới không bị bỏ qua ở evaluate/infer.

## 12. Lệnh chạy và ranh giới giữa hiện có/đề xuất

### 12.1. Lệnh đã có trong repo

Các lệnh dưới đây tồn tại ở snapshot; cần môi trường dependency và dữ liệu phù hợp mới chạy được:

```bash
python -m pip install -r requirements.txt
python -m pytest -q -rs
python scripts/run_pipeline.py smoke-test --improvements --device cpu
python scripts/run_pipeline.py train --model M1 --ip IP3 --variant baseline
python scripts/run_pipeline.py train --model M1 --ip IP3 --variant dual-add
python scripts/run_pipeline.py train --model M1 --ip IP3 --variant dual-gated
python scripts/run_pipeline.py train --model M1 --ip IP3 --variant boundary --boundary-weight 0.2 --boundary-radius 1
```

Không chạy `preprocess --rebuild-splits` chỉ để thêm timing. Giữ processed dataset hiện có khi chỉ xây sidecar metadata.

### 12.2. Lệnh mục tiêu sau khi coding agent hoàn tất

Các file YAML/script/flag sau là **deliverable phải tạo**, chưa có sẵn ở snapshot:

```bash
# Mỗi YAML là config đầy đủ, có outputs_dir riêng.
python scripts/prepare_conditioning_metadata.py --config configs/experiments/meta_film_timing.yaml
python scripts/run_pipeline.py --config configs/experiments/cse.yaml train --model M1 --ip IP3 --variant cse
python scripts/run_pipeline.py --config configs/experiments/global_context.yaml train --model M1 --ip IP3 --variant global-context
python scripts/run_pipeline.py --config configs/experiments/meta_concat_timing.yaml train --model M1 --ip IP3 --variant meta-concat
python scripts/run_pipeline.py --config configs/experiments/meta_film_timing.yaml train --model M1 --ip IP3 --variant meta-film

# Ví dụ chấm val trước, test chỉ sau khi khóa cấu hình.
python scripts/run_pipeline.py --config configs/experiments/meta_film_timing.yaml evaluate --model M1 --ip IP3 --variant meta-film --split val
python scripts/run_pipeline.py --config configs/experiments/meta_film_timing.yaml evaluate --model M1 --ip IP3 --variant meta-film --split test

# Ca mới không cần expert mask; JSON cung cấp raw seconds.
python scripts/run_pipeline.py --config configs/experiments/meta_film_timing.yaml infer --model M1 --ip IP3 --variant meta-film --case path/to/new_case.npz --metadata-json path/to/case_metadata.json --output outputs/new_case
```

Mở rộng `smoke-test --improvements` để kiểm tra đủ variant mới, gồm metadata thiếu/đủ và context trên scan không đồng kích thước. Smoke dùng model nhỏ; không khẳng định VRAM mô hình chuẩn từ smoke.

## 13. Definition of Done cuối cùng

- [ ] Chỉ có đúng 5 nhóm cải tiến trong tài liệu và implementation bàn giao.
- [ ] Mọi variant chạy end-to-end train → validation full scan → checkpoint → resume → evaluate → infer không mask.
- [ ] Baseline parity và test cũ được giữ; checkpoint cũ có compatibility mapping rõ ràng.
- [ ] Dual encoder đúng channel order, tách parameters, fusion đủ mức.
- [ ] Boundary tạo trước crop và chỉ dùng head phụ trong train.
- [ ] cSE là channel excitation 3D ở một decoder block trung gian.
- [ ] Global context đọc toàn scan đúng ca, sample đúng tọa độ, gradient đúng, infer encode một lần/ca.
- [ ] Metadata lấy timing thật, normalize train-only, xử lý missing, cùng tập bệnh nhân và có concat control.
- [ ] Config resolved và artifact hash được lưu/khóa; không ghi đè run khác tham số hoặc seed.
- [ ] Các nguồn nghiên cứu được phân biệt với đề xuất thiết kế và kết quả thực nghiệm thật.
- [ ] Báo rõ test nào đã pass, test nào chưa chạy; không bịa điểm accuracy, latency hoặc tuyên bố SOTA.

## 14. Nguồn và cách sử dụng

Các đường dẫn source repo ở trên áp dụng cho snapshot đã khóa. Các công thức, stage placement, batch schema, giá trị mặc định và acceptance tests trong plan là **đề xuất kỹ thuật cho repo này**, trừ những phần được chỉ rõ là code hiện có. Kết quả trên bộ dữ liệu khác không được chuyển thành lời hứa cải thiện cho SCB-TumorSeg.

- **[R0] Source repo và plan gốc:** [snapshot fc64a831](https://github.com/ngmhoang62/CS406-SCB-TumorSeg/tree/fc64a831c09a8ca79083918682c411135a481910), [plan](https://github.com/ngmhoang62/CS406-SCB-TumorSeg/blob/fc64a831c09a8ca79083918682c411135a481910/docs/scb_tumorseg_image_preprocessing_plan.md), [model](https://github.com/ngmhoang62/CS406-SCB-TumorSeg/blob/fc64a831c09a8ca79083918682c411135a481910/src/models/nnunet3d.py), [dataset](https://github.com/ngmhoang62/CS406-SCB-TumorSeg/blob/fc64a831c09a8ca79083918682c411135a481910/src/datasets/mama_mia.py), [CLI](https://github.com/ngmhoang62/CS406-SCB-TumorSeg/blob/fc64a831c09a8ca79083918682c411135a481910/scripts/run_pipeline.py).
- **[R1] Isensee et al., MICCAI 2024 — nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation.** [Full text](https://arxiv.org/html/2404.09556v2). Dùng làm căn cứ cho controlled baseline và resource-aware reporting; không yêu cầu thay backbone của repo.
- **[R2] Hu et al., CVPR 2018 — Squeeze-and-Excitation Networks.** [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html). Cơ sở global pooling và channel gating.
- **[R3] Roy et al., MICCAI 2018 — Concurrent Spatial and Channel Squeeze & Excitation in Fully Convolutional Networks.** [Full text](https://arxiv.org/html/1803.02579v2). Dùng định nghĩa cSE; không triển khai các biến thể attention khác trong paper.
- **[R4] Hatamizadeh et al., MLMI 2019 — End-to-End Boundary Aware Networks for Medical Image Segmentation.** [Paper](https://arxiv.org/abs/1908.08071). Căn cứ cho auxiliary edge supervision; không tuyên bố head 1×1 của repo là bản tái lập đầy đủ paper.
- **[R5] Kamnitsas et al., Medical Image Analysis 2017 — Efficient Multi-Scale 3D CNN with Fully Connected CRF for Accurate Brain Lesion Segmentation.** [Paper](https://arxiv.org/abs/1603.05959). Chỉ tiếp thu nguyên lý hai mức phân giải local/context. Không sử dụng phần CRF hoặc hậu xử lý của paper.
- **[R6] Lemay et al., MIDL 2021 — Benefits of Linear Conditioning for Segmentation using Metadata.** [Proceedings](https://proceedings.mlr.press/v143/lemay21a.html), [full paper](https://proceedings.mlr.press/v143/lemay21a/lemay21a.pdf). Căn cứ metadata FiLM cho segmentation.
- **[R7] Wang et al., ISBI 2026 — Acquisition Time-Informed Breast Tumor Segmentation from Dynamic Contrast-Enhanced MRI.** [DOI/IEEE](https://doi.org/10.1109/ISBI61048.2026.11515579), [full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13674782/). Nguồn gần đây và sát bài toán nhất cho timing FiLM. Không mang split, preprocessing hay kênh ảnh của paper vào vòng so sánh hiện tại.
- **[R8] MONAI — Sliding-window inference.** [Official docs](https://docs.monai.io/en/1.5.1/inferers.html), [source 1.5.1](https://github.com/Project-MONAI/MONAI/blob/1.5.1/monai/inferers/utils.py). Dùng API `with_coord`, slicing/padding và Gaussian blending; đã đối chiếu source cho chi tiết tọa độ.
- **[R9] PyTorch — grid_sample.** [Official documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.grid_sample.html). Dùng quy ước grid x,y,z, input 5D, align_corners; agent kiểm tra đúng version PyTorch cài trong môi trường triển khai.
- **[R10] Garrucho et al., Scientific Data 2025 — A large-scale multicenter breast cancer DCE-MRI benchmark dataset with expert segmentations.** [Paper](https://www.nature.com/articles/s41597-025-04707-4). Căn cứ dataset; thống kê 1.480 ca và timing coverage trong tài liệu này được kiểm tra trực tiếp từ Excel/CSV của repo.
- **[R11] Garrido-Martínez et al., Sensors 2026 — Metadata Conditioning via Feature-Wise Linear Modulation for Multi-Domain 3D Abdominal Segmentation: A Comparative Study Between U-Net and nnU-Net.** [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC13364302/). Cho thấy lợi ích FiLM phụ thuộc backbone/domain; không coi metadata conditioning luôn cải thiện nnU-Net. Nguồn này chỉ hỗ trợ cách diễn giải, không thêm một nhánh hay loại metadata mới.
