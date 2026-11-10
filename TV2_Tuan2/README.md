# TV2 tuần 2: Sáu run ResUNet

Mở `TV2_Tuan2_ResUNet_6Runs.ipynb` trong Google Colab, gắn Google Drive và chọn GPU. Notebook chứa bản chụp mã từ project, tự cài MONAI và chạy sáu cấu hình IP1/IP2/IP3 × không/có FiLM. Mặc định 120 epoch, batch 2, AdamW, deep supervision và checkpoint mỗi epoch; thay đổi thông số trong cell cấu hình trước khi chạy.

Đường dẫn mặc định dựa trên Drive tuần 1:

- Metadata: `data_real/tv2_step3_1479/splits_metadata_1479.csv`, 1.479 ca, loại `ISPY2_601489`.
- NPZ: `data_real/processed/npz_96x96x96/`, bộ TV1 đã kiểm tra. Tập test không dùng để huấn luyện hoặc lựa chọn checkpoint.
- Kết quả: `data_real/tv2_week2_resunet_1479/M1_1479_v1/`, gồm `experiment.json`, `run01` đến `run06` với `best.pt`, `last.pt`, `history.csv`, `run_summary.json`, và các file tổng hợp.

VOI đã được định vị theo expert mask. Kênh C3 của bộ TV1 ban đầu là PE+CLAHE; `main` cũng mô tả một phiên bản CEHS của TV3. Kiểm tra, thống nhất bộ dữ liệu trước khi so sánh các nhánh; thay `NPZ_DIR` và `IP3_SOURCE_NOTE` nếu chọn bộ CEHS đã xác minh.

Để tiếp tục sau khi ngắt, chạy lại notebook với cùng tên `EXPERIMENT`, dữ liệu và cấu hình. Notebook từ chối trộn checkpoint khi cấu hình hoặc mã khác. Trạng thái ngẫu nhiên không được lưu, nên lần tiếp tục có thể khác một phiên liên tục. Đổi tên thí nghiệm nếu thay dữ liệu hay thông số. Bài kiểm tra bằng dữ liệu giả là smoke test, không phải kết quả huấn luyện.

Cell cuối báo `Hoàn tất: 6/6` khi từng run có trạng thái hoàn thành và checkpoint tốt nhất. Notebook này chưa chạy thực nghiệm thật và chưa có kết quả khoa học sẵn.
