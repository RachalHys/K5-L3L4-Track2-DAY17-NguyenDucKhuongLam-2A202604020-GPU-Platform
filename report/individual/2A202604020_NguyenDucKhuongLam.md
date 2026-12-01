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

Cấu hình được chọn là **conv_bn_fusion**, đạt tốc độ suy luận **3,26 lần** và huấn luyện **3,04 lần** baseline. S2 hoàn thành các phép đo song song, chia dữ liệu và autoscale trên CPU. S3 chưa thực hiện; số liệu S1/S2 đã được xuất cho phần thiết kế.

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

S2 dùng 8 worker cho matrix, có dự đoán được lưu và commit trước khi đo. Sau khi sửa pickle, bảo vệ điểm tạo pool dưới spawn và giới hạn async, matrix chạy đủ 12/12 ô.

| Hạng mục | Kết quả chính |
|---|---|
| W1 — Python thuần | Process nhanh 3,66× so với tuần tự; threads không tăng tốc |
| W2 — SHA-256 | Threads nhanh 6,73×; thư viện nhả GIL khi băm khối lớn |
| W3 — IO cục bộ | Async nhanh 7,92×, với tối đa 8 yêu cầu đồng thời |
| Scaling W1 | 8 process nhanh 4,07× so với 1 process; Amdahl s ≈ 9,77% |
| Chia dữ liệu | 6.000 kiện xử lý đúng một lần, không thiếu/trùng; imbalance 1,0233× |
| Autoscale cùng tải | CPU → queue: p95 chờ 209 → 4 s; chi phí 47.856,4 → 529,6 |

Chi phí autoscale gồm worker-giây và phần phạt chờ quá SLO 2 giây theo lab. Queue dùng nhiều worker-giây hơn để giảm hàng đợi, nhưng p95 vẫn vượt SLO; chưa thể kết luận bảo đảm độ trễ cho mọi tải.

[Dự đoán ban đầu](../../submission/s2/predictions.yaml) và [FINDINGS.md](../../submission/s2/FINDINGS.md) trình bày dự đoán so với số đo, fit Amdahl và so sánh policy. Bằng chứng gồm [matrix](../../results/s2/matrix.json), [scaling](../../results/s2/scale_w1_processes.json), [shard](../../results/s2/shard.json), [CPU](../../results/s2/autoscale_cpu_sim.json), [queue](../../results/s2/autoscale_queue_sim.json) và [s2.json](../../results/s2.json).

### S3 — Thiết kế ứng dụng

Thiết kế S3 chưa thực hiện. Phần này sẽ dùng số liệu S1/S2 để xác định nút thắt, tính số replica, chi phí và cách xử lý hỏng hóc theo [hướng dẫn S3](../../docs/s3-design.md).

## 4. Quyết định kỹ thuật

Tăng batch lên 64 giúp giảm số lần gọi model và số bước cập nhật tham số. Ảnh được giữ ở dạng uint8 khi truyền sang GPU, rồi chuẩn hóa theo batch trong `forward`. Cách tổ chức này giữ nguyên phép resize PIL và bảo đảm cả benchmark lẫn profiler dùng cùng một đường xử lý đầu vào.

Cấu hình cuối kết hợp AMP FP16, bộ nhớ channels-last và truyền bất đồng bộ với bộ nhớ ghim cho train. Khi suy luận, pinning được tắt theo kết quả đo; Conv và BatchNorm được gộp bằng API PyTorch chuẩn trước khi chuyển model sang FP16. Các thay đổi S1 chỉ nằm trong pipeline được phép chỉnh sửa.

Cấu hình được chọn ưu tiên tốc độ và p95 suy luận, trong khi huấn luyện vẫn nhanh hơn baseline 3,04 lần. Phân tích tác động riêng và các đánh đổi nằm trong OPTIMISE.

S2 dùng các cơ chế của thư viện chuẩn: pool spawn, `starmap`, Semaphore và CRC32 trên toàn ID kiện. Policy queue dựa vào backlog và năng lực xử lý, giữ worker đang khởi động và chờ trước khi giảm; không thêm framework cho bài thực hành.

## 5. Khó khăn và cách xử lý

Ở CP1, nguồn CIFAR-10 tải chậm qua một kết nối. Tệp nén được tải từng đoạn từ cùng máy chủ, kiểm tra MD5 rồi xử lý bằng script chuẩn của lab.

Ở S1, AMP tại batch 16 chưa cải thiện suy luận. Pinning cũng cho kết quả khác nhau giữa train và inference. Các phép thử được giữ lại để giải thích vì sao một kỹ thuật phổ biến chỉ có lợi trong điều kiện phù hợp, thay vì áp dụng đồng loạt.

Ở S2, lambda không pickle được dưới spawn, còn tạo pool khi import khiến process con khởi tạo lặp. Việc chia theo kho và dùng `hash()` cũng gây lệch tải, thiếu/trùng kiện. Các lỗi được sửa riêng; kết quả và log trước/sau được giữ để đối chiếu trong FINDINGS.

## 6. Tự đánh giá

| Checkpoint | Trạng thái |
|---|---|
| CP1 — Môi trường và MSSV | Hoàn tất môi trường, dữ liệu và định danh |
| CP2 — GPU | Hoàn thành baseline, profile, 11 lượt thử, phân tích và xuất kết quả |
| CP3 — Song song | Hoàn thành dự đoán, spawn, matrix 12/12, scaling và Amdahl |
| CP4 — Chia dữ liệu và autoscale | Shard đạt, so sánh hai policy, chạy live bổ sung và xuất kết quả |
| CP5 — Thiết kế và tự kiểm | Chưa thực hiện |

Kiểm tra riêng phần script S1 đạt **25/25 điểm ước tính công khai**. Cả 12 lượt hợp lệ trên GPU, đạt yêu cầu về độ khớp, loss và tính nhất quán thời gian; 15 file FROZEN nguyên vẹn. Ngưỡng GPU chưa hiệu chuẩn và phần TA/vấn đáp chưa được chấm. Mỗi cấu hình được đo một lượt, nên chênh lệch nhỏ chưa đủ để kết luận về độ ổn định.

Phần script S2 đạt **30/30 điểm ước tính công khai**; 7 kiểm tra S2 và 11 kiểm tra có sẵn đều đạt. [Kết quả chấm](../../results/score_public.json) hiện là **55/67 điểm script** cho toàn repo, do S3 chưa thực hiện. Điểm TA và seed ẩn chưa được chấm.

Mốc chuẩn bị được lưu ở commit `60ca204`; mỗi lượt S1 có commit ghép đúng mã nguồn và kết quả đo. Bảng phiên bản liên kết các mốc để đối chiếu. S2 lưu riêng dự đoán ở `b921a0e`, rồi đến mốc CP3 và CP4 trong lịch sử Git.

Tôi sử dụng Codex (OpenAI) hỗ trợ thiết lập môi trường, đọc profile và kiểm tra tối ưu S1; giải thích spawn/GIL và gợi ý executor, chia dữ liệu, autoscale S2; gợi ý biên tập báo cáo và STACK.md.

## 7. Tài liệu tham khảo

- [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md) và [SUBMISSION.md](../../SUBMISSION.md): yêu cầu, tiêu chí đánh giá và sản phẩm cần nộp.
- [docs/setup.md](../../docs/setup.md) và [docs/s1-gpu.md](../../docs/s1-gpu.md): chuẩn bị môi trường và quy trình S1.
- [PyTorch — Previous Versions](https://pytorch.org/get-started/previous-versions/): phiên bản PyTorch, torchvision và CUDA.
- [STACK.md](../../submission/s1/STACK.md): cấu hình thực tế và nguồn NVIDIA về tương thích GPU.
- [OPTIMISE.md](../../submission/s1/OPTIMISE.md): phân tích thực nghiệm và tài liệu PyTorch về các kỹ thuật tối ưu.
- [docs/s2-cluster.md](../../docs/s2-cluster.md) và [FINDINGS.md](../../submission/s2/FINDINGS.md): yêu cầu S2, kết quả và tài liệu Python tham khảo.
