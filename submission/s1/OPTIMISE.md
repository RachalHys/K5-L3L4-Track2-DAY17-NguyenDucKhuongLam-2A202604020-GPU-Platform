# S1 — Đo và tối ưu pipeline GPU

## Phương pháp

Đo trên RTX 5060 Ti bằng benchmark chuẩn của lab, dùng cùng dữ liệu, seed và môi trường. Baseline và profile được thu trước khi thay đổi pipeline. Mỗi tag lưu một bản source tại `versions/<tag>/pipeline.py`; benchmark giữ SHA của source tương ứng. Log chạy nằm trong `results/s1/logs/` ở root repo.

## Baseline

Pipeline gốc: batch train/inference 16, `num_workers=0`, tiền xử lý PIL trên CPU, FP32. Baseline hợp lệ trên CUDA: train 1.224,22 ảnh/s; inference 3.819,14 ảnh/s; p95 2,156 ms; agreement 1,000. Profile baseline: chờ dữ liệu 2,8 ms, truyền + tính 16,8 ms mỗi bước (median).

## Lượt amp — nhận định trước khi sửa

Profile baseline cho thấy truyền + tính chiếm phần lớn thời gian; convolution backward và forward chiếm nhiều thời gian GPU. Thử một yếu tố: AMP FP16 cho train/inference, dùng GradScaler cho train và giữ tham số FP32. Giả thuyết: giảm thời gian convolution; cần kiểm tra overhead autocast ở batch nhỏ, agreement ≥ 0,98 và loss tail ≤ 1,15 lần baseline.

Kết quả amp: train 1294.05 ảnh/s; inference 2794.96 ảnh/s; agreement 1.000; loss tail 1.827325. AMP chưa cải thiện inference ở batch 16; overhead chuyển dtype và kernel nhỏ cần được xem xét, chưa thể kết luận chỉ từ khả năng Tensor Core.

## Lượt channels_last — nhận định trước khi sửa

Sau AMP, inference vẫn chậm hơn baseline ở batch nhỏ. Thử riêng layout channels_last cho model và input, giữ AMP và các batch size. Giả thuyết: kernel convolution FP16 tận dụng layout phù hợp hơn; kiểm tra bằng cùng benchmark, không giả định cải thiện trước khi đo.

Kết quả channels_last: train 1241.98, inference 2821.47 ảnh/s; agreement 1.000. Layout riêng chưa giải quyết overhead inference.

## Lượt infer_half — nhận định trước khi sửa

Profile trực tiếp `infer_step` trên model channels_last đã train ghi 230 lần `aten::_to_copy` trong 10 batch, CUDA `copy_` khoảng 1,147 ms trên tổng self CUDA 4,845 ms. Autocast mở lại mỗi batch làm việc chuyển weights lặp lại. Thử riêng chuẩn bị model inference bằng FP16 một lần; giữ AMP train, layout và batch size. Chi phí chuyển model được tính trong cold start; không đưa preprocessing ra ngoài vùng đo.

Kết quả infer_half: train 1417.85, inference 2534.04 ảnh/s; agreement 1.000. Chuyển model FP16 một lần vẫn chưa giúp throughput ở batch 16; không xem giảm copy là bằng chứng tăng tốc end-to-end.

## Lượt train_batch64 — nhận định trước khi sửa

Baseline có 625 optimizer step cho 10.000 ảnh; profile ghi overhead launch và optimizer đáng kể so với kernel nhỏ. Thử riêng batch train 16 → 64 để giảm số step, giữ batch inference 16, AMP, layout và cách chuẩn bị inference. Kiểm tra loss tail vì batch train thay đổi quỹ đạo tối ưu.

Kết quả train_batch64: train 2867.21 ảnh/s, loss tail 1.632227; inference 3606.59 ảnh/s, agreement 1.000.

## Lượt infer_batch64 — nhận định trước khi sửa

Inference vẫn gọi model 125 lần cho 2.000 ảnh, profiler cho thấy overhead launch đáng kể. Thử riêng batch inference 16 → 64, giữ batch train 64 và các yếu tố khác. 2.000 ảnh tạo 32 batch, đủ để harness tính p95 bằng quantile; theo dõi trade-off latency và cold start.

Kết quả infer_batch64: train 2836.04, inference 5741.32 ảnh/s; p95 4.087 ms; agreement 1.000.

## Lượt gpu_normalize — nhận định trước khi sửa

Baseline có 2,8 ms chờ dữ liệu mỗi batch 16; tăng batch inference đã giảm số lần gọi nhưng CPU vẫn thực hiện ToTensor/Normalize cho từng ảnh. Thử một yếu tố: chuyển đổi uint8→float và normalize theo batch trên GPU, giữ nguyên resize PIL 32→64, thứ tự nhãn và thống kê chuẩn hóa. Transport dùng uint8 thay vì float32; normalization được thực hiện trong train/infer_step, không precompute hay cache ảnh ngoài vùng đo. Đối chiếu tensor với transform gốc trước benchmark rồi kiểm agreement/loss bằng harness.

Kết quả gpu_normalize: train 3523.67, inference 11319.00 ảnh/s; loss tail 1.654476; agreement 1.000. Đối chiếu preprocessing ở 8 ảnh train/test: sai số tuyệt đối tối đa 4,768e-7.

## Lượt model_input — nhận định trước khi sửa

Harness profile gọi model trực tiếp, không đi qua infer_step/train_one_epoch; loader uint8 vì vậy cần được xử lý ngay tại đầu vào model. Chuyển đúng cùng normalization sang forward pre-hook, giữ kiến trúc, state_dict, batch, precision và layout. Không thêm tham số hay buffer vào state_dict; benchmark tham chiếu vẫn dùng ResNet-18 gốc. Mục tiêu là nhất quán preprocessing ở mọi đường gọi, đồng thời kiểm tra overhead hook và chạy lại profile chuẩn trên source cuối.

Kết quả model_input: train 3331.88, inference 8406.33 ảnh/s; agreement 1.000. Throughput inference giảm so với gpu_normalize; hook bổ sung đường dispatch nên cần đánh giá cách tích hợp khác, đồng thời chưa loại trừ biến thiên runtime.

## Lượt input_forward — nhận định trước khi sửa

Giữ normalization tại ranh giới model để tương thích profiler, nhưng thay pre-hook bằng override forward của ResNet-18. Đây là một thay đổi cách tích hợp preprocessing; giữ toàn bộ cấu hình đo. Kiểm tra kiến trúc/state_dict và giá trị khởi tạo trùng ResNet-18 gốc trước khi đo để tránh làm thay đổi model tham chiếu.

Kết quả input_forward: train 3431.57, inference 11186.77 ảnh/s; agreement 1.000. State_dict và weights khởi tạo trùng ResNet-18 gốc.

## Lượt pinned_transfer — nhận định trước khi sửa

Sau khi chuyển normalize sang GPU, input uint8 được chuyển CPU→GPU mỗi batch. Thử riêng chiến lược transfer: pin_memory ở loader và non_blocking cho train transfer; các batch, precision, preprocessing và layout giữ nguyên. Pinning với num_workers=0 cũng có overhead CPU, nên chỉ giữ nếu kết quả end-to-end có lợi.

Kết quả pinned_transfer: train 4128.38, inference 8721.28 ảnh/s; agreement 1.000. Pinning giúp train nhưng làm giảm inference trong lượt đo này.

## Lượt train_pinned — nhận định trước khi sửa

Tách tác động pinning theo đường chạy: chỉ tắt pin_memory ở infer_loader, giữ pinning/non_blocking của train và toàn bộ cấu hình còn lại. Mục tiêu là giữ lợi ích train và tránh overhead pinning trên inference; kiểm tra cả throughput, p95 và cold start trước khi chọn export.

Kết quả train_pinned: train 4100.43, inference 12073.91 ảnh/s; p95 2.359 ms; cold start 0.099208 s; loss tail 1.654476; agreement 1.000. Chọn làm source cuối và export vì inference cao nhất trong các lượt đã đo, train đạt 3,35 lần baseline và profiler vẫn dùng được.

## Lượt conv_bn_fusion — nhận định trước khi sửa

Sau các tối ưu cơ bản, profile inference vẫn có 200 lần cudnn_batch_norm trong 10 batch (20 lớp BatchNorm mỗi forward). Trong eval, running statistics đã cố định nên có thể gộp Conv+BatchNorm bằng torch.nn.utils.fuse_conv_bn_eval. Thử riêng fusion ở prepare_for_inference, trước khi chuyển FP16; giữ cách train, batch, layout, normalize và transfer. Kỳ vọng giảm kernel và overhead inference; chi phí fusion phải nằm trong cold start. Kiểm tra agreement ≥ 0,98 vì làm tròn FP16 sau fusion có thể khác tham chiếu.

Kết quả conv_bn_fusion: train 3715.81, inference 12449.54 ảnh/s; p95 1.700 ms; cold 0.099377 s; agreement 1.000. Đã gộp 20 cặp Conv/BN; sai số FP32 trên mẫu kiểm tra 1,431e-6. Giữ fusion vì p95 giảm rõ và inference cao nhất; thay đổi train giữa hai lượt không quy cho fusion do đường train không đổi.
