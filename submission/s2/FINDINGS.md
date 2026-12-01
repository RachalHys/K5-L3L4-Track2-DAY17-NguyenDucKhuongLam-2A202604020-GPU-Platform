# S2 — Song song, chia dữ liệu và autoscale

## 1. Cách thực hiện

S2 chạy trên CPU, Python 3.12.3, dùng thư viện chuẩn và start method `spawn`. Matrix dùng **8 worker**, theo số đã chọn trong [dự đoán ban đầu](predictions.yaml). Dự đoán được commit tại `b921a0e` trước phép đo và giữ nguyên sau khi xem kết quả.

Ở lượt đầu, matrix chạy được 8/12 ô. Ba ô process gặp lỗi truyền hàm lambda, còn async W3 chưa được triển khai. Demo spawn cũng lỗi do tạo pool khi process con nạp lại module. Sau khi sửa, [matrix đạt đủ 12/12 ô](../../results/s2/matrix.json); [kết quả ban đầu](../../results/s2/matrix_initial.json) và [log lỗi spawn](../../results/s2/logs/spawn_initial.log) được giữ để đối chiếu.

Process dùng pool với start method spawn, nhận hàm nhiều đối số và trả kết quả theo thứ tự đầu vào. Demo chỉ tạo pool khi chạy chương trình chính, tránh khởi tạo lặp khi process con nạp lại module. Async giới hạn số yêu cầu đồng thời bằng Semaphore và giữ thứ tự kết quả. Các ô async cho công việc CPU vẫn dùng bộ đo có sẵn của lab.

## 2. Dự đoán và số đo

Bảng dưới so sánh dự đoán ban đầu với kết quả đo. Speed-up được tính so với chạy tuần tự của cùng workload, làm tròn đến hai chữ số thập phân. Dự đoán được giữ nguyên sau phép đo.

| Workload | Cách chạy | Dự đoán | Đo được | Chênh lệch |
|---|---|---:|---:|---:|
| W1 — Python thuần | threads | 0,90× | 0,93× | 0,03× |
| W1 — Python thuần | processes | 3,00× | 3,66× | 0,66× |
| W1 — Python thuần | async | 1,00× | 0,98× | -0,02× |
| W2 — SHA-256 | threads | 4,00× | 6,73× | 2,73× |
| W2 — SHA-256 | processes | 2,50× | 3,59× | 1,09× |
| W2 — SHA-256 | async | 1,00× | 1,00× | 0,00× |
| W3 — IO cục bộ | threads | 7,00× | 7,71× | 0,71× |
| W3 — IO cục bộ | processes | 5,50× | 7,20× | 1,70× |
| W3 — IO cục bộ | async | 7,50× | 7,92× | 0,42× |

- **W1:** threads không tăng tốc do GIL; thêm thread còn có chi phí điều phối. Process chạy được nhiều CPU và nhanh hơn dự đoán, nhưng 16 task vẫn chịu chi phí spawn. Async gần tuần tự vì phép tính chạy đồng bộ trong event loop.
- **W2:** threads tăng tốc cao hơn dự đoán vì thư viện hashlib nhả GIL khi băm khối lớn; mỗi khối của bài là 1 MiB. Process cũng nhanh hơn dự đoán nhưng kém threads. Chi phí khởi tạo, truyền task và điều phối process có thể góp phần tạo chênh lệch; phép đo chưa tách riêng các yếu tố này. Nhả GIL không tự làm các coroutine chạy song song, nên async vẫn gần tuần tự.
- **W3:** cả ba cách song song đều cao hơn dự đoán. Thời gian chờ 60 ms đủ lớn để chồng lấp yêu cầu và bù phần lớn chi phí khởi tạo process. Async và threads gần giới hạn 8 yêu cầu đồng thời; process còn tốn thêm thời gian khởi động.

Chênh lệch nhỏ quanh 1× có thể do thời gian chạy dao động. Kết quả trên phản ánh một lượt đo trên máy thực hành, nên có thể thay đổi khi đổi máy hoặc quy mô công việc.

## 3. Scaling W1 và định luật Amdahl

Phép đo riêng dùng 1/2/4/8 process; mốc tính speed-up là **1 process**, không phải thời gian tuần tự trong matrix.

| Process | Thời gian (s) | Speed-up | Hiệu suất |
|---:|---:|---:|---:|
| 1 | 1,3435 | 1,00× | 100,0% |
| 2 | 0,7150 | 1,88× | 93,9% |
| 4 | 0,3939 | 3,41× | 85,3% |
| 8 | 0,3302 | 4,07× | 50,9% |

Fit công thức S(n) = 1 / [s + (1 − s)/n] bằng bình phương tối thiểu trên dạng tuyến tính T(n)/T(1) = s + (1 − s)/n, dùng các điểm n=2,4,8. Kết quả **s = 0,0977**, tương đương **9,77%** phần tuần tự và chi phí không được giảm khi thêm process. Theo mô hình này, giới hạn tăng tốc khi n rất lớn là khoảng **10,24×**.

Giá trị s này gộp cả thời gian khởi động pool và truyền task, nên không thể hiểu là tỷ lệ các dòng code chạy tuần tự. Với chỉ 16 task, chi phí tạo và điều phối process còn đáng kể; đường Amdahl vì vậy chỉ mô tả gần đúng kết quả đo. Có thể đối chiếu cách tính qua [dữ liệu scaling](../../results/s2/scale_w1_processes.json) và [phép tính fit](../../results/s2/logs/amdahl_fit.log).

## 4. Chia dữ liệu cho worker

Có hai lỗi độc lập: hàm băm chuỗi mặc định có thể cho kết quả khác giữa các process spawn, còn chia theo kho làm lệch tải vì số kiện mỗi kho không đều. Bản sửa tính CRC32 trên **toàn bộ ID kiện**, rồi lấy phần dư theo số worker để chọn worker nhận kiện. Cách này cho cùng kết quả giữa các process và phân tán được các kiện trong cùng kho.

| Chỉ số | Trước sửa | Sau sửa |
|---|---:|---:|
| Xử lý đúng một lần | 4.811 | 6.000 |
| Trùng | 554 | 0 |
| Thiếu | 635 | 0 |
| Imbalance | 2,2113× | 1,0233× |

Bốn worker nhận lần lượt 1.535, 1.474, 1.464 và 1.527 kiện. Imbalance là tải lớn nhất chia tải trung bình: 1.535 / 1.500 = 1,0233, thấp hơn ngưỡng 1,25. [Kết quả ban đầu](../../results/s2/shard_initial.json) và [sau sửa](../../results/s2/shard.json) được giữ nguyên để đối chiếu.

## 5. So sánh autoscale CPU và queue

Hai policy mô phỏng cùng **seed 1819**, tải đến trong 90 giây, năng lực **8 task/giây/worker**, quyết định mỗi **5 giây**, giới hạn **1–16 worker**. Cold start **0,099377 giây** lấy từ [S1 thực đo](../../results/s1.json), không dùng fixture. Sau khi hết tải đến, mô phỏng tiếp tục đến khi xử lý hết hàng đợi.

Policy CPU có sẵn dùng ngưỡng CPU 60%. Công việc chủ yếu chờ IO nên CPU mô phỏng tối đa chỉ 15%. Vì vậy, policy giữ một worker ngay cả khi hàng đợi đã dài.

Policy queue ước lượng số worker cần bổ sung từ số task đang chờ và năng lực một worker trong 5 giây, rồi làm tròn lên. Số worker mục tiêu là giá trị lớn hơn giữa tổng worker hiện có và số worker Ready cộng nhu cầu bổ sung. Cách tính này giữ lại worker đang khởi động mà không đếm hai lần. Policy chỉ giảm về một worker khi không còn worker khởi động và hàng đợi đã trống ít nhất 10 giây hoặc một khoảng cold start, tùy khoảng nào dài hơn.

| Chỉ số | CPU (A) | Queue (B) |
|---|---:|---:|
| Task được phục vụ | 2.331 | 2.331 |
| p95 chờ (s) | 209 | 4 |
| Tỷ lệ task chờ quá 2 s | 95,97% | 12,66% |
| Worker-giây | 294 | 440 |
| Task-giây chờ vượt SLO | 237.812 | 448 |
| Chi phí theo công thức lab | 47.856,4 | 529,6 |

Theo công thức chi phí của lab, CPU có chi phí 294 + 0,2 × 237.812 = 47.856,4; queue có chi phí 440 + 0,2 × 448 = 529,6. Queue dùng nhiều worker-giây hơn nhưng giảm đáng kể phần phạt do chờ quá SLO 2 giây. Chi phí này tính theo đơn vị mô phỏng, không phải tiền thuê GPU. Diễn biến hàng đợi được lưu trong [kết quả CPU](../../results/s2/autoscale_cpu_sim.json) và [kết quả queue](../../results/s2/autoscale_queue_sim.json).

Queue xử lý đợt tăng tải tốt hơn CPU, nhưng **p95 vẫn vượt SLO 2 giây**. Policy chỉ quyết định mỗi 5 giây và tăng worker sau khi hàng đợi xuất hiện, nên vẫn có độ trễ phản ứng. Việc giảm về một worker cũng có thể làm hàng đợi hình thành trở lại. Kết quả cho thấy chi phí được cải thiện, nhưng chưa bảo đảm SLO ở mọi mức tải.

Trong lượt [chạy thật 60 giây](../../results/s2/autoscale_queue_live.json), cả 1.552 yêu cầu đã bắt đầu được xử lý, với p95 chờ **2,306 giây**. Bộ đo ghi nhận lúc task bắt đầu nên chưa xác nhận tất cả đã hoàn tất. Lượt này dùng tải 60 giây, khác với mô phỏng 90 giây, nên không dùng để so chi phí trực tiếp. Log có số worker đang khởi động âm tại bước giảm worker vì bộ đo lấy số Ready trước khi giảm và tổng worker sau khi giảm. Kết quả gốc được giữ nguyên; bảng so sánh A/B ở trên dùng dữ liệu mô phỏng.

## 6. Kiểm tra

Bộ kiểm tra S2 đạt **7/7**, gồm thứ tự kết quả, giới hạn async, hash giữa process và cân bằng shard; policy còn được thử trên 4 seed khác, mỗi seed với 4 mức cold start 0,1/10/25/40 giây. Bộ kiểm tra có sẵn đạt **11/11**. [Log kiểm tra](../../results/s2/logs/tests_final.log), [log kiểm tra có sẵn](../../results/s2/logs/infrastructure_tests.log) và [log chấm công khai](../../results/s2/logs/grade.log) lưu output thực tế.

Phần script S2 đạt **30/30 điểm ước tính công khai**; điểm chính thức còn phụ thuộc seed ẩn và phần TA chấm, vấn đáp. [Kết quả tổng hợp](../../results/s2.json) đã gồm matrix, scaling, shard, hai policy mô phỏng và lượt chạy thật bổ sung.

Nguồn khái niệm: [Python multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html), [hashlib và GIL](https://docs.python.org/3.12/library/hashlib.html), [asyncio Semaphore](https://docs.python.org/3.12/library/asyncio-sync.html), [zlib CRC32](https://docs.python.org/3.12/library/zlib.html#zlib.crc32).
