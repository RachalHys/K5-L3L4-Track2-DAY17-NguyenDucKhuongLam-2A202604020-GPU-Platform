# S3 — Cơ sở đo và kiểm chứng

## Phạm vi phép đo

Phép đo bổ sung dùng checkpoint conv_bn_fusion và pipeline đã chọn ở S1. Mỗi request xử lý một ảnh. CPU và GPU dùng cùng trọng số; CPU chạy FP32, GPU dùng đường FP16 đã tối ưu ở S1.

Quy mô người dùng, tần suất ảnh và cách đặt thiết bị ở S3 là giả định để sizing, không phải số liệu vận hành đã xác minh của LogiX. Năng lực xử lý lấy từ phép đo local dưới đây; chất lượng phân loại ảnh kiện hàng thực chưa được đánh giá.

64 ảnh đầu của tập test CIFAR-10 được phóng thành 1280×720, mã hóa JPEG chất lượng 90 trong bộ nhớ. Mục đích là tạo tải giải mã, resize và suy luận có thể tái lập, không mô phỏng nội dung hoặc độ chính xác trên kiện hàng. Ảnh trung bình 55.048 byte, lớn nhất 69.175 byte, nhỏ hơn giới hạn thiết kế 1 MiB; ảnh thực nhiều chi tiết có thể tốn thời gian giải mã khác.

Tiến trình được ghim vào một CPU logic; PyTorch và BLAS dùng một luồng. Mỗi bước warm-up 16 ảnh rồi chạy 5 vòng, mỗi vòng 64 ảnh. Throughput được tính từ tổng thời gian từng vòng; p95 dùng phân vị 95 của 320 thời gian request. Thời gian GPU gồm truyền đầu vào, suy luận, lấy nhãn và đồng bộ CUDA. Số đo đã được làm tròn khi trình bày; JSON giữ số gốc.

Các phép đo tách tiền xử lý, suy luận CPU, suy luận GPU và hai đường xử lý đầy đủ. Không đo HTTP, truyền mạng, cgroup hoặc Kubernetes. Việc ghim một CPU logic không tương đương hoàn toàn với giới hạn CPU của container. Model đã warm trước các vòng timed; model cold được ghi riêng và không gồm import thư viện, tải image hay lập lịch Pod.

CPU/GPU khớp 100% nhãn trên các lần thử cùng ảnh, cùng trọng số. Đây là kiểm tra tính nhất quán giữa hai cách tính, không phải độ chính xác phân loại.

Để chạy lại cần môi trường uv của bài, dữ liệu CIFAR đã chuẩn bị và checkpoint conv_bn_fusion được giữ trên máy từ S1. Dataset và checkpoint không nằm trong Git; hash trong JSON giúp đối chiếu đúng đầu vào. Không cần tải model hoặc tạo lại số đo S1 chỉ để đọc thiết kế và chạy checker S3.

## Nguồn đối chiếu

- [Kết quả đo bổ sung](../../results/s3/serving_local.json), [output lượt chạy](../../results/s3/logs/serving_local.log) và [script tái lập](measure_serving.py): thời gian từng request, throughput năm vòng, hash pipeline/checkpoint/data và fingerprint môi trường. Script từ chối ghi đè kết quả; cách chạy nằm trong phần mô tả đầu script.
- [S1](../../results/s1.json): throughput GPU 12.449,538286 ảnh/s tại batch 64, cold start 0,099376749 giây. YAML dẫn các giá trị gốc để checker đối chiếu.
- [S2](../../results/s2.json): p95 chờ queue/CPU là 4/209 giây trong mô phỏng cùng tải. Dùng để giải thích tín hiệu scale và cold start, không gán độ trễ này cho ứng dụng.

## Thử tải local

[Script thử tải](probe_load.py) dùng cùng ảnh và model, một CPU logic, một worker giải mã và suy luận lần lượt. Yêu cầu đến đều ở 20/60/150 request/s, mỗi mức 10 giây; thời gian phản hồi tính từ thời điểm dự kiến gửi đến lúc lấy nhãn. Hàng đợi tối đa 32 việc, việc chờ quá 250 ms bị bỏ trước khi suy luận. Đây là luồng CPU gộp để thử dư địa và quá tải, chưa thử trường hợp nhiều ảnh đến cùng lúc, hai dịch vụ qua mạng hoặc độ bền dài hạn.

| Tải (request/s) | Hoàn tất / gửi | Hết hạn | Từ chối do đầy | p95 local của request hoàn tất (ms) |
|---:|---:|---:|---:|---:|
| 20 | 200 / 200 | 0 | 0 | 9,95 |
| 60 | 600 / 600 | 0 | 0 | 9,95 |
| 150 | 1.129 / 1.500 | 168 | 203 | 258,34 |

[Kết quả thử tải](../../results/s3/load_local.json) giữ thời gian từng request hoàn tất, số việc thất bại và hash script; [log](../../results/s3/logs/load_local.log) lưu output. p95 chỉ tính trên request hoàn tất nên phải đọc cùng số hết hạn/từ chối. Ở tải 150 request/s, không được coi việc p95 còn thấp hơn một giây là đạt SLO cho toàn bộ yêu cầu.

## Đối chứng độ phức tạp của ảnh

Ảnh phóng từ CIFAR-10 tương đối nhẹ, nên phép đối chứng bổ sung dùng 16 ảnh nhiễu ngẫu nhiên với seed 17, cùng kích thước 1280×720 và JPEG chất lượng 90. Mỗi ảnh khoảng 826.689 byte, lớn nhất 827.174 byte, vẫn dưới giới hạn 1 MiB. Đây là đầu vào tổng hợp để gây tải giải mã lớn hơn, không phải ảnh kiện hàng hoặc phép thử độ chính xác.

| Phần đo | Vòng chậm nhất (request/s) | Trung bình (ms) | p95 (ms) |
|---|---:|---:|---:|
| Tiền xử lý ảnh nhiều chi tiết | 107,89 | 8,800 | 9,742 |
| Toàn đường CPU | 68,59 | 14,335 | 14,742 |

Mỗi bước warm-up 16 ảnh và đo 5 vòng × 16 ảnh. Thử tải mỗi mức 10 giây hoàn tất 200/200 request ở 20 request/s và 600/600 ở 60 request/s, không có việc hết hạn hoặc bị từ chối; p95 lần lượt 14,91 và 14,51 ms. Kết quả cho thấy ảnh nhiều chi tiết làm giảm dư địa; một lượt ngắn chưa chứng minh độ bền hoặc trường hợp xấu nhất của mọi ảnh hợp lệ.

[Script đối chứng](probe_inputs.py), [kết quả gốc](../../results/s3/input_sensitivity.json) và [log](../../results/s3/logs/input_sensitivity.log) được giữ riêng. Bảng sizing dùng X=100 request/s và W=0,008800 s cho tiền xử lý từ phép đối chứng này. Phương án CPU gộp dùng X=60 request/s. Kết quả trước đó vẫn được giữ nguyên để thấy vì sao thiết kế được điều chỉnh.

## Giả định thiết kế

Tải 20 request/s, SLO 1 giây, cold start Pod 2/20 giây, giới hạn ảnh, ngân sách RAM và đơn giá CPU là giả định. W của bảng sizing lấy từ trung bình local; throughput làm tròn xuống bội 10 từ vòng chậm nhất. Tiền xử lý và phương án gộp chọn phép thử ảnh nhiều chi tiết chậm hơn. Mức sử dụng 70% là phần dự phòng thiết kế, chưa xác nhận SLO toàn dịch vụ dưới tải đồng thời.

Chi phí chính tính theo cấu hình giữ sẵn 24 giờ. Trường hợp chạy theo ca tám giờ có mức compute cơ bản 0,32 USD/ngày, chưa gồm thời gian bật trước và dừng sau ca; đây là phương án dự toán thêm, chưa được cấu hình trong manifest.

Tài liệu Kubernetes chính thức được đối chiếu ngày 02/12/2026 cho CPU HPA, CPU requests, probes và cấp phát GPU. Thiết kế và manifest được kiểm tra riêng với checker của lab; không coi việc YAML hợp lệ là bằng chứng image hoặc endpoint đã chạy trên cluster.

Đơn giá GPU đối chiếu tính bằng 429 / (3 × 365 × 24) + 0,18 × 0,10 = 0,034324 USD/GPU-giờ. [NVIDIA công bố](https://investor.nvidia.com/news/press-release-details/2025/NVIDIA-Blackwell-GeForce-RTX-Arrives-for-Every-Gamer-Starting-at-299/default.aspx) mức MSRP 429 USD cho bản 16 GB lúc ra mắt năm 2025; đây không phải giá thị trường hiện tại. [Thông số NVIDIA](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/) ghi TGP 180 W, được dùng làm ngân sách công suất thay vì nhận là điện đo thực tế. Tuổi thọ ba năm, điện 0,10 USD/kWh và phân bổ phần cứng theo 8.760 giờ/năm là giả định. Chưa tính khấu hao toàn máy, thời gian nhàn rỗi hoặc tiền thuê cloud.

## Kết quả kiểm tra bài nộp

[Lượt kiểm tra cuối](../../results/s3/logs/submission_final.log) đạt 14/14 mục trạng thái và 18/18 mục S3, tương ứng 12/12 điểm script S3; tổng điểm ước tính công khai là 67/67. Kiểm tra bổ sung đối chiếu nguồn đo, replica, Little, headroom, chi phí, giới hạn API và phiên bản model; tính lại trung bình, p95 và số việc thành công/thất bại từ mẫu gốc, đồng thời xác nhận bằng chứng S1/S2 được giữ nguyên. [Phép tính băng thông](../../results/s3/logs/workflow_review.log) được kiểm riêng theo giới hạn ảnh và tải peak.

Sáu resource trong ba manifest đạt [kiểm tra schema offline](../../results/s3/logs/schema_logix.log) theo [OpenAPI Kubernetes v1.34.0](https://github.com/kubernetes/kubernetes/blob/v1.34.0/api/openapi-spec/swagger.json). Việc kiểm schema dùng môi trường uv tạm, không đổi dependency của bài. Schema và checker không kiểm được hành vi endpoint, image có sẵn hoặc khả năng triển khai trên cluster.
