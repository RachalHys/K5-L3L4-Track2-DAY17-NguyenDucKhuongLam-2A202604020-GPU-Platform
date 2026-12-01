# S1 — Đo và tối ưu pipeline GPU

## 1. Phương pháp và nhận định ban đầu

Thí nghiệm dùng RTX 5060 Ti, 10.000 ảnh train, 2.000 ảnh test và seed 17. Mỗi lượt huấn luyện một epoch, sau đó đo suy luận và so dự đoán với model FP32 có cùng trọng số. Dữ liệu, optimizer và bộ đo của lab được giữ nguyên.

Pipeline gốc được đo và phân tích trước khi sửa. [Profile baseline](../../results/s1/profile_baseline_summary.json) ghi median **2,761 ms chờ dữ liệu** và **16,787 ms truyền + tính** mỗi bước ở batch 16. Convolution và optimizer chiếm nhiều thời gian; vì vậy, các thử nghiệm đầu tập trung vào FP16, cách bố trí bộ nhớ và kích thước batch. Chuẩn hóa ảnh trên CPU được khảo sát tiếp sau khi tăng batch.

Mỗi tag kế thừa một tag cha và thay một yếu tố. [Nhật ký thí nghiệm](versions/EXPERIMENT_LOG.md) giữ nhận định trước từng thay đổi; [bảng phiên bản](versions/README.md) liên kết mã nguồn với hash trong kết quả đo.

## 2. Kết quả các lượt đo

Tốc độ huấn luyện và suy luận tính bằng ảnh/giây. Loss là trung bình ở 20% bước train cuối. Các giá trị được làm tròn từ JSON gốc; cả 12 lượt đều chạy hợp lệ trên CUDA và khớp 100% với tham chiếu FP32 cùng trọng số.

| Tag | Huấn luyện | Suy luận | Loss cuối epoch |
|---|---:|---:|---:|
| [baseline](../../results/s1/bench_baseline.json) | 1.224,22 | 3.819,14 | 1,882780 |
| [amp](../../results/s1/bench_amp.json) | 1.294,05 | 2.794,96 | 1,827325 |
| [channels_last](../../results/s1/bench_channels_last.json) | 1.241,98 | 2.821,47 | 1,871893 |
| [infer_half](../../results/s1/bench_infer_half.json) | 1.417,85 | 2.534,04 | 1,871893 |
| [train_batch64](../../results/s1/bench_train_batch64.json) | 2.867,21 | 3.606,59 | 1,632227 |
| [infer_batch64](../../results/s1/bench_infer_batch64.json) | 2.836,04 | 5.741,32 | 1,632227 |
| [gpu_normalize](../../results/s1/bench_gpu_normalize.json) | 3.523,67 | 11.319,00 | 1,654476 |
| [model_input](../../results/s1/bench_model_input.json) | 3.331,88 | 8.406,33 | 1,654476 |
| [input_forward](../../results/s1/bench_input_forward.json) | 3.431,57 | 11.186,77 | 1,654476 |
| [pinned_transfer](../../results/s1/bench_pinned_transfer.json) | 4.128,38 | 8.721,28 | 1,654476 |
| [train_pinned](../../results/s1/bench_train_pinned.json) | 4.100,43 | 12.073,91 | 1,654476 |
| [conv_bn_fusion](../../results/s1/bench_conv_bn_fusion.json) | 3.715,81 | 12.449,54 | 1,654476 |

## 3. Phân tích từng thay đổi

1. **`amp` — từ `baseline`.** Thời gian tính lớn là cơ sở thử AMP FP16 và GradScaler. Huấn luyện tăng nhẹ nhưng suy luận giảm từ 3.819,14 xuống 2.794,96 ảnh/s ở batch 16. Đây là một thay đổi không giúp ích cho đường suy luận trong phép đo này.

2. **`channels_last` — từ `amp`.** Thử cách bố trí bộ nhớ phù hợp hơn với convolution FP16. Kết quả suy luận gần lượt AMP và vẫn dưới baseline; chưa đủ cơ sở kết luận lợi ích riêng của cách bố trí bộ nhớ ở batch nhỏ.

3. **`infer_half` — từ `channels_last`.** [Profile suy luận](../../results/s1/logs/infer_channels_last_profile.log) ghi 230 lần `aten::_to_copy` trong 10 batch. Model được chuyển sang FP16 một lần ở bước chuẩn bị để giảm việc đổi kiểu số lặp lại. Tốc độ vẫn giảm, cho thấy việc xử lý một loại chi phí chưa đủ để tăng tốc toàn pipeline.

4. **`train_batch64` — từ `infer_half`.** Với batch 16, một epoch có 625 bước cập nhật tham số. Tăng riêng batch train lên 64 giảm còn 157 bước, cải thiện tốc độ huấn luyện và vẫn đạt điều kiện kiểm tra loss. Batch suy luận giữ nguyên.

5. **`infer_batch64` — từ `train_batch64`.** Tăng riêng batch suy luận lên 64 giảm số lần gọi model từ 125 xuống 32 trên 2.000 ảnh. Tốc độ tăng, nhưng p95 mỗi batch cũng tăng so với tag cha; đây là đánh đổi cần theo dõi khi chọn batch phục vụ.

6. **`gpu_normalize` — từ `infer_batch64`.** CPU vẫn đổi kiểu số và chuẩn hóa từng ảnh. Giữ resize PIL, truyền ảnh uint8 rồi chuẩn hóa theo batch trên GPU giúp suy luận tăng từ 5.741,32 lên 11.319,00 ảnh/s. Chi phí chuẩn hóa vẫn nằm trong phép đo, không được tính trước hoặc lưu cache ảnh ngoài vòng lặp.

7. **`model_input` — từ `gpu_normalize`.** Profiler chuẩn gọi model trực tiếp nên cần xử lý input uint8 ngay tại model. Chuẩn hóa được chuyển vào pre-hook. Cách này giữ nguyên state_dict nhưng giảm tốc độ trong lượt đo, nên cần thử cách tích hợp khác.

8. **`input_forward` — từ `model_input`.** Chuyển cùng phép chuẩn hóa từ hook vào `forward` của ResNet-18 để dùng thống nhất cho benchmark và profiler. Tốc độ suy luận tăng trở lại. Kiểm tra xác nhận tên tham số và giá trị khởi tạo trùng model gốc.

9. **`pinned_transfer` — từ `input_forward`.** Thử bộ nhớ ghim (`pin_memory`) và `non_blocking` để hỗ trợ truyền CPU–GPU bất đồng bộ. Huấn luyện nhanh hơn nhưng suy luận chậm hơn trong lượt đo; chưa thể áp dụng cùng một lựa chọn cho cả hai đường chạy.

10. **`train_pinned` — từ `pinned_transfer`.** Tắt riêng pinning ở loader suy luận và giữ pinning cho train. Suy luận đạt 12.073,91 ảnh/s; kết quả này là cơ sở thử thêm việc giảm số phép toán trong model khi eval.

11. **`conv_bn_fusion` — từ `train_pinned`.** Profile cho thấy 20 lớp BatchNorm còn được gọi trong mỗi lượt suy luận. Khi eval, dùng `fuse_conv_bn_eval` để gộp các cặp Conv–BatchNorm trước khi chuyển FP16. Tốc độ suy luận tăng 3,11%, p95 giảm 27,95% và cold start tăng 0,17% so với tag cha. Đường train không đổi nên không quy dao động tốc độ train giữa hai lượt cho fusion.

Các lượt đầu cho thấy FP16 và channels-last không tự bảo đảm tăng tốc ở batch nhỏ. Profile ghi nhận chi phí chuyển kiểu số và gọi kernel; tăng batch và chuyển chuẩn hóa ảnh theo batch sang GPU mang lại cải thiện rõ hơn. Mỗi tag đo một lượt, vì vậy không coi chênh lệch nhỏ là kết luận ổn định hoặc dùng thay đổi riêng inference để giải thích dao động train.

## 4. Cấu hình được chọn và đánh đổi

Chọn **conv_bn_fusion** vì có tốc độ suy luận cao nhất và p95 thấp trong các lượt đã đo. So với baseline, suy luận nhanh **3,26 lần**, huấn luyện nhanh **3,04 lần**. p95 giảm từ **2,156 xuống 1,700 ms/batch**; cold start tăng từ **0,090319 lên 0,099377 s**.

Cấu hình gồm batch train/inference 64, `num_workers=0`, AMP FP16 với GradScaler và bộ nhớ channels-last. Resize PIL được giữ nguyên; ảnh uint8 được truyền sang GPU rồi chuẩn hóa trong `forward`. Train dùng pinned memory và non-blocking, còn loader suy luận không dùng pinning.

Trước khi suy luận, gộp 20 cặp Conv–BatchNorm bằng API chuẩn [fuse_conv_bn_eval](https://docs.pytorch.org/docs/2.14/generated/torch.nn.utils.fuse_conv_bn_eval.html), rồi chuyển model FP16. State_dict khi train vẫn tương thích ResNet-18 gốc; việc gộp chỉ diễn ra sau khi đọc checkpoint và được tính trong cold start.

Kết quả được xuất bằng `python run.py s1 export --tag conv_bn_fusion`. [s1.json](../../results/s1.json) giữ **X_gpu = 12.449,54 ảnh/s**, **T_cold = 0,099377 s** và batch 64 cho S2/S3. Mã nguồn hiện tại khớp phiên bản của tag được chọn.

## 5. Kiểm tra và phạm vi số đo

| Kiểm tra | Kết quả và bằng chứng |
|---|---|
| Chuẩn hóa ảnh | [8 ảnh thuộc hai split](../../results/s1/logs/preprocess_check.log), sai số tối đa 4,768e-7 so với transform gốc |
| Kiến trúc khi train | [State_dict và trọng số khởi tạo](../../results/s1/logs/model_check.log) trùng ResNet-18 gốc |
| Gộp Conv–BatchNorm | [Đủ 20 cặp](../../results/s1/logs/fusion_check.log), sai số FP32 trên mẫu kiểm tra tối đa 1,431e-6 |
| Kết quả và mã nguồn | [Cả 12 lượt](../../results/s1/logs/validation_final.log) đạt độ khớp, loss, số ảnh, số bước, thời gian và hash; 15 file FROZEN nguyên vẹn |

Điều kiện loss là không quá 1,15 lần baseline, tương ứng **2,165197**. Tất cả lượt đo đều đạt. Tuy nhiên, loss sau một epoch chưa thay thế đánh giá chất lượng model trên tập độc lập; độ khớp 100% với tham chiếu cũng không phải độ chính xác phân loại 100%.

Tốc độ suy luận tính trên cả vòng lặp lấy batch, truyền dữ liệu và `infer_step`. **p95 chỉ đo `infer_step` sau khi truyền dữ liệu lên GPU**; ở cấu hình cuối, bước này gồm cả chuẩn hóa ảnh trên GPU. Nó chưa gồm thời gian gom batch hoặc chờ trong hàng đợi. Vì vậy, cần đánh giá thêm tải đến và thời gian gom batch trước khi kết luận về SLO 200 ms.

**Cold start của bộ đo** gồm tạo model, nạp bộ trọng số đã đọc, chuẩn bị model và chạy batch đầu. Import framework, đọc checkpoint từ đĩa và tạo loader nằm ngoài khoảng thời gian này. Giá trị 0,099377 s không đại diện cho toàn bộ quá trình khởi động một dịch vụ.

[Profile mã nguồn cuối](../../results/s1/profile_conv_bn_fusion_summary.json) ghi 3,438 ms chờ dữ liệu và 11,709 ms truyền + tính mỗi batch 64. Profiler dùng vòng train FP32 riêng, không chạy AMP train hay fusion inference; số này không thay thế tốc độ benchmark. Do batch khác nhau, cũng không so trực tiếp thời gian mỗi bước với profile baseline batch 16.

Kiểm tra riêng phần script S1 đạt **25/25 điểm ước tính công khai**. Ngưỡng GPU chưa hiệu chuẩn (`GPU_THRESHOLDS_CALIBRATED=False`); phần TA và vấn đáp chưa chấm.

## 6. Bằng chứng và tái lập

JSON và log thực thi được giữ nguyên trong `results/s1/`. Checkpoint model và trace profiler lưu local theo `.gitignore`. Mã nguồn từng tag nằm trong [bảng phiên bản](versions/README.md); để đo lại, dùng phiên bản tương ứng với tag mới, tránh ghi đè kết quả đã lưu. Commit `60ca204` giữ mốc chuẩn bị; các lượt S1 được tách thành commit theo tag và vẫn giữ bản mã nguồn riêng để đối chiếu.

```bash
source .venv/bin/activate
python run.py s1 report
```

Tham khảo: [hướng dẫn S1](../../docs/s1-gpu.md), [PyTorch AMP](https://docs.pytorch.org/docs/2.14/notes/amp_examples.html), [channels-last](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html). Đánh giá hiệu quả các kỹ thuật dựa trên số đo local nêu trên.
