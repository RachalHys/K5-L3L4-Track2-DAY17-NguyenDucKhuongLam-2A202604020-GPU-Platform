# LogiX-VN — Dịch vụ phân loại ảnh kiện hàng tại trạm phân loại

## 1. Ứng dụng và tải

Dịch vụ nhận ảnh kiện hàng tại trạm phân loại của LogiX-VN, xử lý và trả nhãn dự đoán về vị trí gửi. Thiết kế chọn chủ đề gợi ý của [bài lab](../../docs/s3-design.md), dùng lại model S1.

Thiết kế mở rộng từ một lên 100 người tại các vị trí xử lý kiện trong trạm. Thiết bị tại mỗi vị trí gửi một ảnh JPEG; hệ thống kiểm tra, resize, chạy model rồi trả nhãn, mã request và phiên bản model. Giới hạn đầu vào là 1 MiB và 1280×720 pixel.

Model giữ nguyên kiến trúc, trọng số và tiền xử lý của S1, với mười lớp CIFAR-10. Trong bài này, model dùng để thử năng lực xử lý của hệ thống. Muốn dùng kết quả để phân luồng kiện thực, cần đánh giá chất lượng trên ảnh kiện hàng có nhãn phù hợp.

| Giả định | Giá trị và cơ sở |
|---|---|
| Tải trung bình trong ca | 4 ảnh/s: mỗi vị trí phát sinh trung bình một ảnh mỗi 25 giây |
| Tải cao điểm | 20 ảnh/s trong 15 phút khi kiện về dồn theo chuyến: mỗi vị trí phát sinh một ảnh mỗi 5 giây |
| Thời gian có tải | 8 giờ/ngày, tương đương 115.200 request/ngày |
| SLO | Mục tiêu p95 dưới 1 giây cho lần gửi đầu khi có worker sẵn sàng, để kết quả về trước lượt ảnh tiếp theo ở nhịp peak 5 giây/vị trí |

Quy mô và tải là giả định thiết kế, chưa phải số liệu khảo sát LogiX. Tần suất trên tính theo ảnh thiết bị gửi trong lúc xử lý kiện, với các vị trí gửi lệch thời điểm; phép thử tải đến đều chưa kiểm chứng đợt nhiều ảnh đến cùng lúc. Tải trung bình 4 ảnh/s đã gồm đợt peak; ngoài peak khoảng 3,48 ảnh/s. Peak bằng 5 lần trung bình trong ca; trung bình cả ngày là 1,33 request/s. Bài tính thêm trường hợp tải tăng gấp ba, lên 60 request/s.

Theo dõi p95 cùng tỷ lệ thành công của lần gửi đầu. Request bị từ chối hoặc timeout vẫn được tính là thất bại, kể cả khi lần thử lại thành công.

## 2. Nút thắt và cơ sở lựa chọn

S1 đạt 12.449,54 ảnh/s với batch 64; con số này không đại diện cho dịch vụ nhận từng ảnh. Vì vậy, phép đo bổ sung dùng batch 1, một CPU logic và checkpoint cùng cấu hình S1, với 64 ảnh JPEG thử nghiệm qua 5 vòng.

| Phần được đo local | Vòng chậm nhất (ảnh/s) | Trung bình (ms/ảnh) | p95 (ms/ảnh) |
|---|---:|---:|---:|
| Giải mã, resize và tạo tensor | 270,96 | 3,661 | 3,845 |
| Suy luận CPU | 195,01 | 4,983 | 5,277 |
| Suy luận GPU, gồm truyền đầu vào và lấy nhãn | 667,66 | 1,465 | 1,522 |
| Toàn đường xử lý CPU | 111,46 | 8,846 | 9,221 |
| Toàn đường xử lý CPU→GPU | 172,86 | 5,608 | 5,882 |

Với bộ ảnh nhẹ, suy luận chậm hơn tiền xử lý. GPU giúp giảm thời gian suy luận, còn CPU vẫn có dư địa cho tải 20 ảnh/s. S2 cho thấy cần chọn tín hiệu scale theo loại công việc: với tải chờ IO, policy queue có p95 chờ 4 giây, so với 209 giây của policy CPU. Hai bước tính toán ở S3 dùng CPU nên chọn HPA theo CPU, đồng thời theo dõi hàng đợi để phát hiện thời gian chờ tăng.

Các số trên đo local với ảnh phóng từ CIFAR-10, chưa gồm HTTP, mạng và Kubernetes. Cách đo và kết quả gốc nằm trong [MEASUREMENTS.md](MEASUREMENTS.md).

Thử một worker CPU có hàng đợi giới hạn trong 10 giây mỗi mức tải: ở 20 và 60 request/s, worker xử lý đủ 200/200 và 600/600 request, p95 khoảng 9,95 ms. Ở 150 request/s, chỉ 1.129/1.500 request hoàn tất, 168 hết hạn và 203 bị từ chối do đầy hàng đợi. Vì vậy, thiết kế cần giới hạn hàng đợi và từ chối sớm khi quá tải.

Phép đối chứng dùng JPEG tổng hợp nhiều chi tiết, cùng kích thước, khoảng 827 KB và dưới giới hạn 1 MiB. Tiền xử lý còn 107,89 ảnh/s; toàn đường CPU còn 68,59 ảnh/s. Tiền xử lý lúc này chậm hơn suy luận, nên bài chọn kết quả này cho sizing. Thử ở 20 và 60 request/s vẫn hoàn tất đủ yêu cầu, p95 lần lượt 14,91 và 14,51 ms. Đây là phép thử chi phí giải mã, không đánh giá nhãn nghiệp vụ.

## 3. Sizing và cold start

Chọn mức sử dụng mục tiêu 70%. Năng lực dùng để tính được làm tròn xuống bội 10 từ vòng đo chậm nhất; W là thời gian trung bình local của từng bước, không phải p95.

| Tầng | X (request/s) | W (s) | Replica min / peak | L tại peak | Cold start dự toán | λ × T_cold |
|---|---:|---:|---:|---:|---:|---:|
| API, tiền xử lý | 100 | 0,008800 | 1 / 1 | 0,1760 | 2 s | 40 request |
| Phân loại CPU | 190 | 0,004983 | 1 / 1 | 0,0997 | 20 s | 400 request |

Mọi request đều đi qua hai tầng, nên share = 1. Tại 20 request/s, công thức ⌈λ × share / (X × 0,7)⌉ cho một replica mỗi tầng. Little cho L = λW; ở đây W và L chỉ xét phần tính local, chưa gồm mạng và hàng đợi. Khi tải tăng lên 60 request/s, công thức vẫn cho một replica mỗi tầng; năng lực qua HTTP cần được kiểm tra khi triển khai.

Cold start 2/20 giây là dự toán cho Pod. S1 đo 0,099377 giây, còn phép đo batch 1 bổ sung là 0,524 giây; cả hai đều chưa gồm khởi động Pod. Nếu scale từ zero ở peak, tầng model có thể dồn 400 request. Vì vậy giữ min=1 khi dịch vụ hoạt động; nếu mất worker, trả lỗi sớm thay vì giữ request vượt SLO.

## 4. Kiến trúc và autoscale

```mermaid
flowchart LR
    U[100 người tại các vị trí<br/>trong trạm phân loại] --> G[Gateway HTTPS giả định có sẵn]
    G --> A[API và tiền xử lý<br/>Deployment CPU]
    A --> Q[Hàng đợi trong worker<br/>tối đa 32 việc, TTL 250 ms]
    Q --> M[Phân loại<br/>Deployment CPU]
    M --> R[Nhãn, mã request<br/>và phiên bản model]
    R --> U
    H[HPA CPU 70%<br/>1–2 replica mỗi tầng] -.-> A
    H -.-> M
```

API kiểm tra và resize ảnh, chuyển tensor uint8 3×64×64 cho tầng phân loại qua Service. Mã request duy nhất trên toàn dịch vụ giúp phía gửi nhận đúng kết quả; phiên bản model giúp truy lại khi có thay đổi. Hai Deployment cho phép theo dõi, cập nhật và scale riêng từng bước. Ở tải hiện tại, phương án gộp cũng đủ năng lực và rẻ hơn; phần chi phí so sánh hai cách này.

Mỗi replica API giới hạn tám request đang xử lý hoặc đợi phản hồi, với một luồng tiền xử lý và thời gian chờ giải mã tối đa 25 ms. Worker model có hàng đợi 32 việc, TTL 250 ms; việc hết hạn được bỏ trước khi suy luận. Khi đầy hoặc quá hạn, trả 429; khi không có model Ready, trả 503 sớm.

Phía gửi giữ ảnh và thử lại tối đa hai lần với lỗi tạm thời, có giãn cách ngẫu nhiên và theo Retry-After. Chỉ phía gửi retry; lỗi ảnh 400/413 cần sửa đầu vào trước khi gửi lại. Nếu vẫn thất bại, báo gửi chưa thành công và giữ ảnh để người thao tác chủ động gửi lại; chỉ hiển thị kết quả phân loại khi nhận được phản hồi hợp lệ. [AWS Builders’ Library](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/).

Giả định các điểm truy cập qua mạng nội bộ/VPN và gateway HTTPS đã có của doanh nghiệp. Gateway xử lý xác thực và chuyển tiếp đến API; hai Service trong manifest là nội bộ, không trực tiếp mở cho Internet. Cấu hình và chi phí gateway nằm ngoài phần compute đang tính.

HPA dùng CPU request 1 vCPU làm cơ sở tính utilization và cần Metrics Server. Chu kỳ HPA mặc định là 15 giây, còn mất thêm thời gian chuẩn bị Pod; vì vậy HPA không xử lý kịp burst trong vài trăm ms. Hàng đợi giới hạn và từ chối sớm bảo vệ dịch vụ trong lúc chờ scale. Cảnh báo tuổi việc trên 100 ms trong 30 giây giúp phát hiện nghẽn; scale-down chờ 300 giây để tránh tăng giảm liên tục. Nếu tải chủ yếu do IO, cần xem lại tín hiệu scale thay vì chỉ tăng ngưỡng CPU. [Kubernetes HPA](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/).

Ngân sách SLO đề xuất gồm 300 ms gửi ảnh/mạng, 50 ms API, 250 ms chờ, 50 ms suy luận, 50 ms trả kết quả và 300 ms dự phòng. Mốc 300 ms giả định mạng nội bộ/VPN đủ băng thông; với một ảnh 1 MiB cần khoảng 28 Mbit/s upload hiệu dụng. Nếu cả 20 ảnh/s đều đạt 1 MiB, băng thông chung vào dịch vụ cần khoảng 168 Mbit/s, chưa kể overhead. Đây là mục tiêu thiết kế; cần load-test toàn dịch vụ để xác nhận.

## 5. Lựa chọn GPU và chia sẻ tài nguyên

Chọn CPU cho cả hai tầng, nên GPU-giờ tối thiểu và peak đều bằng 0. Phép đo local cho thấy cách này đủ dư địa với tải giả định. Nếu model hoặc tải thay đổi, phương án đối chiếu dùng một RTX 5060 Ti 16 GB riêng, cùng loại đã đo; hiệu năng trên T4 hoặc H100 cần được đo lại.

Chỉ có một ứng dụng, một nhóm sử dụng nên chưa cần MIG, MPS, time-slicing hoặc Kueue. Nếu thêm GPU, cấp một GPU nguyên mỗi replica qua NVIDIA device plugin. [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/).

## 6. Manifest và điều kiện sẵn sàng

Ba manifest mô tả [API](manifests/api.yaml), [tầng phân loại](manifests/classifier.yaml) và [autoscale](manifests/autoscale.yaml), gồm hai Deployment, hai Service và hai HPA. Mỗi replica có 1 vCPU; API giới hạn 512 MiB RAM, model 2 GiB. Đây là mức dự toán tài nguyên, chưa được thử dưới cgroup.

Các image là tên dự kiến, chưa build hoặc triển khai trong lab. API nhận JPEG; tầng model nhận tensor 3×64×64 và tải checkpoint S1 được đóng trong image, đối chiếu bằng hash. Theo thiết kế, readiness chỉ đạt sau khi kiểm tra checkpoint và suy luận thử; liveness kiểm tra tiến trình độc lập. Startup probe cho phép tối đa 60 giây để khởi động. [Kubernetes probes](https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/).

Rolling update model giữ bản cũ đến khi bản mới Ready, nên cần tài nguyên cho một Pod bổ sung. HPA không tạo thêm node: cluster phải đủ chỗ cho tối đa bốn replica và phần dự phòng cập nhật từng tầng. Nếu hết tài nguyên, Pod mới có thể Pending và không tăng được năng lực.

## 7. Khi hệ thống gặp lỗi

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Ảnh lỗi hoặc vượt giới hạn | Kiểm tra số byte, kích thước và lỗi giải mã; thống kê tỷ lệ ảnh bị từ chối theo nguyên nhân | Trả 400/413, yêu cầu gửi lại; không đưa vào hàng đợi |
| Hàng đợi tăng khi nhiều vị trí xử lý kiện cùng gửi ảnh | Tuổi việc, tỷ lệ 429 và p95 toàn request | API giới hạn tám request, chờ giải mã tối đa 25 ms; queue model 32, TTL 250 ms; retry có giãn cách |
| Checkpoint thiếu hoặc sai sau cập nhật | Kiểm tra hash, đầu ra và suy luận thử; Pod chưa Ready sau 60 s | Giữ bản cũ khi cập nhật; rollback; trả 503 sớm nếu không có model Ready |
| Nhãn kém tin cậy do ảnh mờ hoặc đổi miền dữ liệu | Tỷ lệ nhãn sai trên tập ảnh có nhãn phù hợp, kèm số phản hồi báo sai theo phiên bản | Yêu cầu gửi ảnh rõ hơn; tạm dừng hoặc rollback phiên bản làm chất lượng giảm |
| Gắn kết quả vào nhầm lượt ảnh khi phản hồi về khác thứ tự | Phía gửi đối chiếu mã request, đếm phản hồi không khớp | Bỏ phản hồi không khớp; không gán theo thứ tự đến, giữ mã request khi retry cùng ảnh |

Phương án cơ bản có thể gián đoạn khi Pod hoặc node hỏng, sau đó khôi phục và thử lại có giới hạn. Nếu dịch vụ trực tiếp điều khiển phân luồng kiện và phải chạy liên tục, cần thêm replica trên node khác và tính lại chi phí. Một replica mỗi tầng chưa đáp ứng mức sẵn sàng đó.

## 8. Chi phí và phương án rẻ hơn

Giả định đơn giá phân bổ nội bộ **0,02 USD/replica-giờ** cho 1 vCPU và phần RAM đi kèm, không phải báo giá cloud. Bảng dưới lấy cấu hình giữ sẵn 24 giờ làm mốc dự toán đơn giản, chưa cần lịch bật/tắt theo ca. Số request/ngày là 4 × 8 × 3.600 = 115.200. Chi phí chỉ gồm compute, chưa tính thiết bị chụp, Internet, lưu ảnh dài hạn, vận hành và thuế.

| Phương án | GPU-giờ/ngày min / peak | Compute/ngày (USD) | USD/1.000 request |
|---|---:|---:|---:|
| Hai tầng CPU, mỗi tầng một replica | 0 / 0 | 0,9600 | 0,00833 |
| Gộp vào một replica CPU | 0 / 0 | 0,4800 | 0,00417 |
| API CPU và một worker GPU | 24 / 24 | 1,7838 | 0,01548 |

Phương án chính tính bằng 2 × 24 × 0,02 = 0,96 USD/ngày, ở cả cấu hình min và peak đã sizing. Nếu HPA giữ tổng cộng bốn replica cả ngày, compute là 1,92 USD. Nếu đơn giá phân bổ tăng gấp đôi, dự toán cơ bản cũng tăng thành 1,92 USD/ngày, tương đương 0,01667 USD/1.000 request.

Nếu ca làm cố định tám giờ, bật dịch vụ trước ca và dừng sau ca sẽ tiết kiệm hơn: riêng tám giờ phục vụ tốn 2 × 8 × 0,02 = 0,32 USD/ngày, cộng thời gian khởi động và kết thúc ca. Đây là lựa chọn phù hợp khi đã xác nhận không có yêu cầu ngoài ca; manifest hiện tại vẫn mô tả cấu hình chạy liên tục.

Với ảnh nhiều chi tiết, phương án CPU gộp lấy năng lực 60 request/s sau làm tròn, tương ứng 42 request/s ở mục tiêu 70%. Một replica đủ cho peak 20; tại 60 request/s cần hai replica, cùng số vCPU và mức chi phí của cấu hình tách tầng. Phương án gộp rẻ hơn ở tải thấp nhưng không scale hoặc cập nhật riêng từng bước.

Phương án GPU dùng dự toán **0,034324 USD/GPU-giờ**, gồm phân bổ giá card trong ba năm và ngân sách điện, cộng hai vCPU điều khiển và tiền xử lý. Các giả định và nguồn tham khảo nằm trong [phương pháp đo và dự toán](MEASUREMENTS.md).

Các giả định và phép tính nằm trong [design.yaml](design.yaml). Thiết kế ưu tiên tách hai bước để dễ theo dõi và cập nhật; với tải hiện tại, có thể chọn phương án gộp để giảm chi phí. Trước vận hành, cần kiểm tra SLO qua HTTP và chất lượng nhãn trên ảnh kiện hàng thực.
