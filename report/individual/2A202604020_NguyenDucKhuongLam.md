# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

| Thông tin | Nội dung |
|---|---|
| Họ và tên | Nguyễn Đức Khương Lam |
| MSSV | 2A202604020 |
| Email | 26ai.lamndk@vinuni.edu.vn |
| Khóa / bài lab | K5 · L3/L4 · Track 2 · Day17 |
| Ngày học Day17 | Chưa xác nhận theo lịch lớp |
| Repo bài nộp | [K5-L3L4-Track2-DAY17-NguyenDucKhuongLam-2A202604020-GPU-Platform](https://github.com/RachalHys/K5-L3L4-Track2-DAY17-NguyenDucKhuongLam-2A202604020-GPU-Platform) |
| Môi trường thực hành | Linux WSL2, Python 3.12.3, uv; GPU NVIDIA RTX 5060 Ti 16 GB |

## 2. Tóm tắt cách làm

Sau khi chuẩn bị môi trường và dữ liệu ở CP1, S1 được thực hiện trên RTX 5060 Ti bằng công cụ đo chuẩn của lab. Pipeline gốc được đo làm mốc (baseline), sau đó phân tích thời gian bằng profiler và thử lần lượt 11 thay đổi. Các thử nghiệm tập trung vào kiểu số FP32/FP16, cách bố trí bộ nhớ, kích thước batch, chuẩn hóa ảnh và truyền dữ liệu CPU–GPU.

Cấu hình được chọn là **conv_bn_fusion**, đạt tốc độ suy luận **3,26 lần** và huấn luyện **3,04 lần** baseline. S2 và S3 chưa thực hiện; số liệu S1 đã được xuất để sử dụng cho các phần tiếp theo.

## 3. Kết quả và bằng chứng

### CP1 — Chuẩn bị môi trường

Môi trường Python được tách trong `.venv` và quản lý bằng uv. S1 dùng GPU local; S2 sử dụng CPU trên cùng máy và giữ chung MSSV trong [student.txt](../../submission/student.txt).

| Hạng mục | Kết quả | Bằng chứng |
|---|---|---|
| GPU | RTX 5060 Ti, VRAM 16.311 MiB, compute capability 12.0 | [env.json](../../results/env.json) |
| Phần mềm GPU | Driver 610.88; PyTorch 2.14.1+cu130; CUDA build 13.0 | [env.json](../../results/env.json) |
| Môi trường S2 | Python 3.12.3; kiểm tra spawn và IO cục bộ đều đạt | [local.json](../../results/local.json) |
| Dữ liệu | 10.000 ảnh train, 2.000 ảnh test; cân bằng theo 10 lớp | [Script chuẩn bị dữ liệu](../../lab/s1/prepare_data.py) |

Tập dữ liệu được lưu tại `data/cifar10k.npz` trên máy thực hành. Thư mục `data/` được Git bỏ qua theo quy định nộp bài. Phiên bản phần mềm và lệnh cài đặt nằm trong [STACK.md](../../submission/s1/STACK.md).

### S1 — Đo và tối ưu trên một GPU

S1 thực hiện trên GPU local; chưa sử dụng fixture. Bảng dưới đối chiếu baseline với cấu hình cuối, lấy số trực tiếp từ các JSON gốc và làm tròn khi trình bày.

| Chỉ số | Baseline | conv_bn_fusion |
|---|---:|---:|
| Huấn luyện (ảnh/s) | 1.224,22 | 3.715,81 |
| Suy luận (ảnh/s) | 3.819,14 | 12.449,54 |
| Loss trung bình ở 20% bước cuối | 1,882780 | 1,654476 |
| p95 suy luận (ms/batch) | 2,156 | 1,700 |
| Cold start theo bộ đo (s) | 0,090319 | 0,099377 |
| Độ khớp với FP32 cùng trọng số | 100% | 100% |

Độ khớp 100% không phải độ chính xác phân loại. p95 đo thời gian `infer_step`, chưa bao gồm toàn bộ thời gian xử lý một request; cold start cũng giới hạn theo phạm vi bộ đo. Cách đọc các chỉ số được giải thích trong [OPTIMISE.md](../../submission/s1/OPTIMISE.md).

Các bằng chứng chính:

- [Baseline](../../results/s1/bench_baseline.json), [cấu hình cuối](../../results/s1/bench_conv_bn_fusion.json) và [s1.json](../../results/s1.json): kết quả đo và đầu vào cho S2/S3.
- [OPTIMISE.md](../../submission/s1/OPTIMISE.md): nhận định, thay đổi, kết quả từng lượt và lý do chọn cấu hình.
- [Phiên bản mã nguồn](../../submission/s1/versions/README.md) và [log kiểm tra](../../results/s1/logs/validation_final.log): đối chiếu mã với kết quả đo, độ khớp, loss và thời gian.

### S2 — Cụm worker

Môi trường S2 đã kiểm tra đạt. Dự đoán, matrix, đường scaling, chia dữ liệu và autoscale chưa thực hiện. Công cụ kiểm tra gợi ý 8 worker; số worker cho matrix sẽ được chọn khi lập dự đoán trước phép đo.

### S3 — Thiết kế ứng dụng

Thiết kế S3 chưa thực hiện. Phần này sẽ dùng số liệu S1/S2 để xác định nút thắt, tính số replica, chi phí và cách xử lý hỏng hóc theo [hướng dẫn S3](../../docs/s3-design.md).

## 4. Quyết định kỹ thuật

Tăng batch lên 64 giúp giảm số lần gọi model và số bước cập nhật tham số. Ảnh được giữ ở dạng uint8 khi truyền sang GPU, rồi chuẩn hóa theo batch trong `forward`. Cách tổ chức này giữ nguyên phép resize PIL và bảo đảm cả benchmark lẫn profiler dùng cùng một đường xử lý đầu vào.

Cấu hình cuối kết hợp AMP FP16, bộ nhớ channels-last và truyền bất đồng bộ với bộ nhớ ghim cho train. Khi suy luận, pinning được tắt theo kết quả đo; Conv và BatchNorm được gộp bằng API PyTorch chuẩn trước khi chuyển model sang FP16. Các thay đổi chỉ nằm trong pipeline được phép chỉnh sửa.

Cấu hình được chọn ưu tiên tốc độ và p95 suy luận, trong khi huấn luyện vẫn nhanh hơn baseline 3,04 lần. Phân tích tác động riêng và các đánh đổi nằm trong OPTIMISE.

## 5. Khó khăn và cách xử lý

Ở CP1, nguồn CIFAR-10 tải chậm qua một kết nối. Tệp nén được tải từng đoạn từ cùng máy chủ, kiểm tra MD5 rồi xử lý bằng script chuẩn của lab.

Ở S1, AMP tại batch 16 chưa cải thiện suy luận. Pinning cũng cho kết quả khác nhau giữa train và inference. Các phép thử được giữ lại để giải thích vì sao một kỹ thuật phổ biến chỉ có lợi trong điều kiện phù hợp, thay vì áp dụng đồng loạt.

## 6. Tự đánh giá

| Checkpoint | Trạng thái |
|---|---|
| CP1 — Môi trường và MSSV | Hoàn tất môi trường, dữ liệu và định danh |
| CP2 — GPU | Hoàn thành baseline, profile, 11 lượt thử, phân tích và xuất kết quả |
| CP3 — Song song | Chưa thực hiện |
| CP4 — Chia dữ liệu và autoscale | Chưa thực hiện |
| CP5 — Thiết kế và tự kiểm | Chưa thực hiện |

Kiểm tra riêng phần script S1 đạt **25/25 điểm ước tính công khai**. Cả 12 lượt hợp lệ trên GPU, đạt yêu cầu về độ khớp, loss và tính nhất quán thời gian; 15 file FROZEN nguyên vẹn. Ngưỡng GPU chưa hiệu chuẩn và phần TA/vấn đáp chưa được chấm. Mỗi cấu hình được đo một lượt, nên chênh lệch nhỏ chưa đủ để kết luận về độ ổn định.

Mốc chuẩn bị được lưu ở commit `60ca204`; mỗi lượt S1 có commit ghép đúng mã nguồn và kết quả đo. Bảng phiên bản liên kết các mốc để đối chiếu.

Tôi sử dụng Codex (OpenAI) hỗ trợ thiết lập môi trường GPU, đọc profile, tối ưu và kiểm tra pipeline S1, đồng thời gợi ý nội dung và cách trình bày báo cáo, STACK.md.

## 7. Tài liệu tham khảo

- [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md) và [SUBMISSION.md](../../SUBMISSION.md): yêu cầu, tiêu chí đánh giá và sản phẩm cần nộp.
- [docs/setup.md](../../docs/setup.md) và [docs/s1-gpu.md](../../docs/s1-gpu.md): chuẩn bị môi trường và quy trình S1.
- [PyTorch — Previous Versions](https://pytorch.org/get-started/previous-versions/): phiên bản PyTorch, torchvision và CUDA.
- [STACK.md](../../submission/s1/STACK.md): cấu hình thực tế và nguồn NVIDIA về tương thích GPU.
- [OPTIMISE.md](../../submission/s1/OPTIMISE.md): phân tích thực nghiệm và tài liệu PyTorch về các kỹ thuật tối ưu.
