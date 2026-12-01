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

Bài lab triển khai theo ba phần: đo và tối ưu pipeline ResNet-18 trên GPU; khảo sát các cách chạy song song và autoscale worker; thiết kế ứng dụng AI cho tải tăng 100 lần. Throughput và cold start từ S1 là đầu vào cho các phần tiếp theo.

Hiện đã hoàn tất chuẩn bị môi trường và dữ liệu. S1 sử dụng GPU local; S2 chạy CPU trên cùng máy. Baseline, profile và các thí nghiệm S1/S2 chưa được thực hiện. Thiết kế S3 sẽ được xây dựng sau khi có số liệu thực nghiệm.

## 3. Kết quả và bằng chứng

### Chuẩn bị môi trường

| Hạng mục | Kết quả | Bằng chứng |
|---|---|---|
| GPU | RTX 5060 Ti, VRAM 16.311 MiB, compute capability 12.0 | [env.json](../../results/env.json) |
| Driver / framework | Driver 610.88; PyTorch 2.14.1+cu130; CUDA build 13.0 | [env.json](../../results/env.json) |
| Python / spawn / IO cục bộ | Các kiểm tra đều đạt | [local.json](../../results/local.json) |
| Số worker gợi ý | 8; số worker cho matrix chưa được chọn | [local.json](../../results/local.json) |
| Định danh học viên | MSSV thống nhất trước khi đo | [student.txt](../../submission/student.txt) |

Dữ liệu `data/cifar10k.npz` gồm 10.000 ảnh train và 2.000 ảnh test, cân bằng theo 10 lớp. File được tạo bằng script chuẩn của lab và lưu local theo quy định không nộp dữ liệu lớn. Cấu hình và lệnh cài đặt được lưu tại [AGENTS.md](../../AGENTS.md).

### S1 — Một GPU

S1 thực hiện trên GPU local; chưa sử dụng fixture.

[STACK.md](../../submission/s1/STACK.md) trình bày stack phần cứng–phần mềm và hai tình huống tương thích CUDA. Môi trường đã sẵn sàng cho baseline và profile; chưa có số đo throughput, p95 latency hoặc cold start.

Bằng chứng tiếp theo: `results/s1/bench_baseline.json`, ít nhất ba lượt tối ưu hợp lệ, profile summary, `results/s1.json` và `submission/s1/OPTIMISE.md`.

### S2 — Cụm worker

Kiểm tra môi trường S2 đã đạt. Matrix, scaling, shard và hai policy autoscale chưa được chạy. Dự đoán cần được lưu và commit trước matrix; giá trị 8 worker trong kiểm tra môi trường chỉ là gợi ý của harness.

Bằng chứng tiếp theo: `submission/s2/predictions.yaml`, các kết quả trong `results/s2/`, `results/s2.json` và `submission/s2/FINDINGS.md`.

### S3 — Thiết kế scale ứng dụng

Chưa thực hiện thiết kế S3. Phần này sẽ sử dụng số liệu S1/S2 để xác định nút thắt, sizing, tín hiệu scale, chi phí và phương án xử lý hỏng hóc theo [tám yêu cầu thiết kế](../../docs/s3-design.md).

Bằng chứng tiếp theo: `submission/s3/design.yaml`, `DESIGN.*` và 2–4 file manifest.

## 4. Quyết định kỹ thuật

S1 và S2 sử dụng cùng máy local để giữ thống nhất source, môi trường và định danh học viên. Môi trường Python được tách trong `.venv` và quản lý bằng uv; PyTorch dùng bản CUDA 13.0 có hỗ trợ `sm_120`, tương ứng với RTX 5060 Ti.

Các quyết định về batch size, precision, số worker và policy scale sẽ được đánh giá sau baseline và profile. Mỗi lượt tối ưu cần thay một yếu tố và giữ code tương ứng với tag đo.

## 5. Khó khăn và cách xử lý

Nguồn CIFAR-10 chính thức tải chậm khi dùng một kết nối. Archive được tải theo các đoạn song song từ cùng máy chủ, sau đó kiểm tra MD5 `c58f30108f718f92721af3b95e74349a` trước khi chạy lại lệnh chuẩn `s1 data`. Tập dữ liệu đầu ra đã được kiểm tra số ảnh, định dạng và cân bằng nhãn.

Sau setup, dữ liệu gốc dư và các file tạm đã được dọn. Môi trường Python, tập dữ liệu sử dụng cho lab và bằng chứng kiểm tra được giữ lại.

## 6. Tự đánh giá

| Checkpoint | Trạng thái |
|---|---|
| CP1 — Môi trường và MSSV | Hoàn tất kiểm tra môi trường, chuẩn bị dữ liệu và định danh |
| CP2 — GPU | Đã có STACK; chưa đo baseline, profile và các lượt tối ưu |
| CP3 — Song song | Chưa có dự đoán, matrix và đường scaling |
| CP4 — Shard và autoscale | Chưa thực hiện |
| CP5 — Thiết kế và tự kiểm | Chưa thực hiện |

Bằng chứng hiện tại xác nhận môi trường sẵn sàng chạy lab; chưa đủ để đánh giá hiệu năng hoặc điểm S1/S2/S3. Điểm script cần được đối chiếu cùng nội dung phân tích và vấn đáp.

Tôi sử dụng Codex (OpenAI) hỗ trợ đọc hiểu yêu cầu lab, thiết lập môi trường uv/PyTorch cho RTX 5060 Ti, kiểm tra CUDA và spawn/IO, đồng thời gợi ý nội dung và cách trình bày báo cáo, STACK.md.

## 7. Tài liệu tham khảo

- [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md) và [SUBMISSION.md](../../SUBMISSION.md): tiêu chí thực hiện, đánh giá và nộp bài.
- [docs/setup.md](../../docs/setup.md) và [docs/s1-gpu.md](../../docs/s1-gpu.md): chuẩn bị môi trường và quy trình đo S1.
- [PyTorch — Previous Versions](https://pytorch.org/get-started/previous-versions/): lựa chọn phiên bản PyTorch, torchvision và CUDA.
- [STACK.md](../../submission/s1/STACK.md): cấu hình thực tế và tài liệu NVIDIA về tương thích driver, cubin và PTX.
- [prepare_data.py](../../lab/s1/prepare_data.py): chuẩn bị CIFAR-10 qua torchvision.
