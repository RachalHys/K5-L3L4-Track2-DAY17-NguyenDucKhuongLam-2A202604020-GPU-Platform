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

Cấu hình được chọn là **conv_bn_fusion**, đạt tốc độ suy luận **3,26 lần** và huấn luyện **3,04 lần** baseline. S2 hoàn thành các phép đo song song, chia dữ liệu và autoscale trên CPU. S3 dùng số liệu S1/S2 và phép đo batch 1 bổ sung để thiết kế dịch vụ phân loại ảnh kiện hàng cho 100 người tại các vị trí tác nghiệp trong trạm.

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

S2 so sánh các cách chạy song song với 8 worker. Dự đoán được lưu và commit trước khi đo. Các lỗi ban đầu về truyền hàm, khởi tạo process và async đã được xử lý; matrix sau sửa chạy đủ 12/12 ô.

| Hạng mục | Kết quả chính |
|---|---|
| [W1 — Python thuần](../../results/s2/matrix.json) | Process nhanh 3,66× so với tuần tự; threads không tăng tốc |
| [W2 — SHA-256](../../results/s2/matrix.json) | Threads nhanh 6,73×; thư viện nhả GIL khi băm khối lớn |
| [W3 — IO cục bộ](../../results/s2/matrix.json) | Async nhanh 7,92×, với tối đa 8 yêu cầu đồng thời |
| [Scaling W1](../../results/s2/scale_w1_processes.json) | 8 process nhanh 4,07× so với 1 process; Amdahl s ≈ 9,77% |
| [Chia dữ liệu](../../results/s2/shard.json) | 6.000 kiện xử lý đúng một lần, không thiếu/trùng; imbalance 1,0233× |
| Autoscale cùng tải | [CPU](../../results/s2/autoscale_cpu_sim.json) → [queue](../../results/s2/autoscale_queue_sim.json): p95 chờ 209 → 4 s; chi phí 47.856,4 → 529,6 |

Chi phí autoscale gồm worker-giây và phần phạt chờ quá SLO 2 giây theo lab. Queue dùng nhiều worker-giây hơn nhưng giảm đáng kể thời gian chờ và tổng chi phí. Tuy vậy, p95 vẫn vượt SLO 2 giây.

[Dự đoán ban đầu](../../submission/s2/predictions.yaml), [phân tích chi tiết](../../submission/s2/FINDINGS.md) và [kết quả tổng hợp S2](../../results/s2.json) cung cấp cơ sở cho các nhận xét trên. Các số liệu trong bảng được liên kết tới kết quả gốc.

### S3 — Thiết kế ứng dụng

S3 chọn dịch vụ phân loại ảnh kiện hàng tại trạm phân loại của LogiX-VN theo gợi ý Day 17, dùng lại model S1. Kịch bản mở rộng từ một lên 100 người tại các vị trí tác nghiệp; ảnh phát sinh trong luồng xử lý kiện và kết quả được trả về đúng lượt gửi. Giả định các vị trí gửi lệch thời điểm, tải trung bình 4 ảnh/s trong ca 8 giờ, cao điểm 20 ảnh/s và SLO p95 một giây. Quy mô và tải là giả định thiết kế, chưa phải số liệu vận hành của LogiX.

Đối chứng cả ảnh nhẹ và ảnh nhiều chi tiết cho thấy CPU còn dư địa với tải này. Thiết kế tách API/tiền xử lý và phân loại để theo dõi, cập nhật riêng từng bước. Mỗi tầng cần một replica ở peak, mục tiêu sử dụng 70% và có thể scale tối đa hai replica. Thử một worker CPU local ở 20 và 60 request/s xử lý đủ yêu cầu với cả hai loại đầu vào; p95 khoảng 9,95–14,91 ms. Lượt thử quá tải ghi rõ số việc hết hạn và bị từ chối; GPU được giữ làm phương án so sánh.

Với cấu hình chạy liên tục 24 giờ làm mốc, chi phí compute dự toán là 0,96 USD/ngày, tương đương 0,00833 USD/1.000 request theo đơn giá nội bộ giả định. Gộp vào một replica CPU giảm còn 0,48 USD/ngày, đổi lại không scale hoặc cập nhật riêng từng bước. Nếu ca làm cố định, bật dịch vụ theo ca sẽ tiết kiệm thêm. Thiết kế có năm tình huống hỏng hóc, gồm cả nguy cơ gắn kết quả vào nhầm lượt ảnh khi có nhiều vị trí cùng gửi.

[Thiết kế S3](../../submission/s3/DESIGN.md) giải thích tám nội dung; [bảng tính định lượng](../../submission/s3/design.yaml) lưu các giả định và giá trị tính toán. Ba manifest mô tả [API](../../submission/s3/manifests/api.yaml), [tầng phân loại](../../submission/s3/manifests/classifier.yaml) và [autoscale](../../submission/s3/manifests/autoscale.yaml). [Cơ sở đo và kiểm chứng](../../submission/s3/MEASUREMENTS.md) phân biệt số đo local với mục tiêu dịch vụ. Chưa triển khai trên Kubernetes hoặc xác nhận SLO qua mạng; model CIFAR-10 chưa được đánh giá trên ảnh kiện hàng thực.

## 4. Quyết định kỹ thuật

Tăng batch lên 64 giúp giảm số lần gọi model và số bước cập nhật tham số. Ảnh được giữ ở dạng uint8 khi truyền sang GPU, rồi chuẩn hóa theo batch trong `forward`. Cách tổ chức này giữ nguyên phép resize PIL và bảo đảm cả benchmark lẫn profiler dùng cùng một đường xử lý đầu vào.

Cấu hình cuối kết hợp AMP FP16, bộ nhớ channels-last và truyền bất đồng bộ với bộ nhớ ghim cho train. Khi suy luận, pinning được tắt theo kết quả đo; Conv và BatchNorm được gộp bằng API PyTorch chuẩn trước khi chuyển model sang FP16. Các thay đổi S1 chỉ nằm trong pipeline được phép chỉnh sửa.

Cấu hình được chọn ưu tiên tốc độ và p95 suy luận, trong khi huấn luyện vẫn nhanh hơn baseline 3,04 lần. Phân tích tác động riêng và các đánh đổi nằm trong OPTIMISE.

Ở S2, các cách chạy đều dùng thư viện chuẩn. Process được tạo bằng spawn; async có giới hạn số yêu cầu đồng thời. Dữ liệu được chia bằng CRC32 trên toàn ID kiện để giữ kết quả ổn định giữa các process và tránh lệch tải theo kho. Policy queue dựa vào hàng đợi, tính cả worker đang khởi động và có khoảng chờ trước khi giảm số worker.

Ở S3, lựa chọn CPU dựa trên đường xử lý từng ảnh thay vì lấy throughput GPU batch 64 làm năng lực toàn dịch vụ. Kiến trúc hai tầng giúp theo dõi và cập nhật riêng từng bước; phương án gộp được so sánh để thấy chi phí của việc tách tầng.

## 5. Khó khăn và cách xử lý

Ở CP1, nguồn CIFAR-10 tải chậm qua một kết nối. Tệp nén được tải từng đoạn từ cùng máy chủ, kiểm tra MD5 rồi xử lý bằng script chuẩn của lab.

Ở S1, AMP tại batch 16 chưa cải thiện suy luận. Pinning cũng cho kết quả khác nhau giữa train và inference. Các phép thử được giữ lại để giải thích vì sao một kỹ thuật phổ biến chỉ có lợi trong điều kiện phù hợp, thay vì áp dụng đồng loạt.

Ở S2, các lỗi truyền hàm và khởi tạo pool được phát hiện khi chạy bằng spawn. Phần chia dữ liệu cũng gặp hai vấn đề riêng: phân bố theo kho không đều và kết quả băm có thể khác giữa các process. Sau khi xử lý từng nguyên nhân, matrix chạy đủ và dữ liệu không còn thiếu hoặc trùng kiện. Phần phân tích S2 giữ kết quả trước/sau để đối chiếu.

## 6. Tự đánh giá

| Checkpoint | Trạng thái |
|---|---|
| CP1 — Môi trường và MSSV | Hoàn tất môi trường, dữ liệu và định danh |
| CP2 — GPU | Hoàn thành baseline, profile, 11 lượt thử, phân tích và xuất kết quả |
| CP3 — Song song | Hoàn thành dự đoán, spawn, matrix 12/12, scaling và Amdahl |
| CP4 — Chia dữ liệu và autoscale | Shard đạt, so sánh hai policy, chạy live bổ sung và xuất kết quả |
| CP5 — Thiết kế và tự kiểm | Hoàn thành thiết kế, phép đo bổ sung, ba manifest và kiểm tra tính nhất quán |

Kiểm tra riêng phần script S1 đạt **25/25 điểm ước tính công khai**. Cả 12 lượt hợp lệ trên GPU, đạt yêu cầu về độ khớp, loss và tính nhất quán thời gian; 15 file FROZEN nguyên vẹn. Ngưỡng GPU chưa hiệu chuẩn và phần TA/vấn đáp chưa được chấm. Mỗi cấu hình được đo một lượt, nên chênh lệch nhỏ chưa đủ để kết luận về độ ổn định.

Phần script S2 đạt **30/30 điểm ước tính công khai**; 7 kiểm tra S2 và 11 kiểm tra có sẵn đều đạt. S3 đạt **18/18 kiểm tra tính nhất quán**, tương ứng **12/12 điểm script**. [Kết quả chấm](../../results/score_public.json) hiện là **67/67 điểm script** cho toàn repo. Manifest còn được đối chiếu schema Kubernetes và các phép tính chi phí được kiểm riêng; điểm TA và seed ẩn chưa được chấm.

Các mốc thực hiện được lưu trong lịch sử Git; dự đoán S2 được commit trước phép đo. [Bảng phiên bản S1](../../submission/s1/versions/README.md) liên kết mã nguồn với kết quả từng lượt để đối chiếu.

Tôi sử dụng Codex (OpenAI) hỗ trợ thiết lập môi trường, đọc lỗi và phân tích profile; hỗ trợ xây dựng, rà soát mã tối ưu pipeline GPU S1, executor, chia dữ liệu và autoscale S2; tham khảo tài liệu, gợi ý kiến trúc, sizing và kiểm tra tính nhất quán S3; gợi ý biên tập báo cáo và STACK.md.

## 7. Tài liệu tham khảo

- [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md) và [SUBMISSION.md](../../SUBMISSION.md): yêu cầu, tiêu chí đánh giá và sản phẩm cần nộp.
- [docs/setup.md](../../docs/setup.md) và [docs/s1-gpu.md](../../docs/s1-gpu.md): chuẩn bị môi trường và quy trình S1.
- [PyTorch — Previous Versions](https://pytorch.org/get-started/previous-versions/): phiên bản PyTorch, torchvision và CUDA.
- [STACK.md](../../submission/s1/STACK.md): cấu hình thực tế và nguồn NVIDIA về tương thích GPU.
- [OPTIMISE.md](../../submission/s1/OPTIMISE.md): phân tích thực nghiệm và tài liệu PyTorch về các kỹ thuật tối ưu.
- [docs/s2-cluster.md](../../docs/s2-cluster.md) và [FINDINGS.md](../../submission/s2/FINDINGS.md): yêu cầu S2, kết quả và tài liệu Python tham khảo.
- [Hướng dẫn S3](../../docs/s3-design.md) và [thiết kế LogiX-VN](../../submission/s3/DESIGN.md): yêu cầu thiết kế, số liệu và tài liệu Kubernetes/NVIDIA tham khảo.
