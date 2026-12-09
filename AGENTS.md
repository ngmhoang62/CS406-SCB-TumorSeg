# AGENTS.md — Quy ước làm việc cho AI Agent (`SCB-TumorSeg`)

## 1. Quy trình bắt buộc theo từng phiên yêu cầu

1. **Trước khi thực hiện bất kỳ yêu cầu nào của người dùng:** Luôn đọc [`PROJECT_STATE.md`](PROJECT_STATE.md) để nắm đầy đủ ngữ cảnh mới nhất (mốc git, cấu hình môi trường, dữ liệu, các bản vá/tối ưu đã làm và trạng thái thực nghiệm trên Google Drive).
2. **Sau khi hoàn thành yêu cầu:** Nếu có bất kỳ thay đổi nào (mã nguồn, cấu hình, notebook, kiểm thử, dữ liệu, đồng bộ Google Drive, hoặc kết quả thực nghiệm mới), bắt buộc cập nhật lại [`PROJECT_STATE.md`](PROJECT_STATE.md) trước khi trả lời kết thúc.

## 2. Ràng buộc kỹ thuật cần nhớ

- Shell local là **Windows PowerShell 5.1** (không dùng `&&` hay `||`).
- **Không** ghi đè bản PyTorch CUDA (`2.14.1+cu126`) hoặc bản vá SimpleITK Unicode trong `venv/`.
- Giữ tương thích `canonical_run` với các checkpoint đã huấn luyện; **không** tự ý commit/push lên GitHub nếu người dùng chưa yêu cầu.
- **Không** chạy `evaluate --split test` trước khi người dùng chốt mô hình cuối cùng (tránh test leakage).
