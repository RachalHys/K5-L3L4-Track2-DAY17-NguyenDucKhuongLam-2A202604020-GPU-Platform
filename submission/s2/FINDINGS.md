# S2 — Song song, chia dữ liệu và autoscale

## 1. Cách thực hiện

S2 chạy trên CPU, Python 3.12.3, dùng thư viện chuẩn và start method `spawn`. Matrix dùng **8 worker**, theo số đã chọn trong [dự đoán ban đầu](predictions.yaml). Dự đoán được commit tại `b921a0e` trước phép đo và giữ nguyên sau khi xem kết quả.

Matrix ban đầu chạy được 8/12 ô: ba ô process lỗi pickle lambda và ô async W3 chưa được viết. Demo spawn cũng lỗi vì tạo pool ngay khi module bị import lại. [JSON ban đầu](../../results/s2/matrix_initial.json) và [log spawn](../../results/s2/logs/spawn_initial.log) được giữ riêng; [matrix sau sửa](../../results/s2/matrix.json) đủ 12/12 ô.

`run_processes` dùng `Pool.starmap` trong context spawn để gọi hàm với nhiều đối số và giữ thứ tự kết quả. Demo tạo pool trong khối `if __name__ == "__main__"`. Async dùng Semaphore giới hạn concurrency và `gather` trả kết quả theo thứ tự đầu vào; không đưa việc CPU sang thread để thay đổi phép đo.

## 2. Dự đoán và số đo

Speed-up so với chạy tuần tự của cùng workload. Số được làm tròn từ JSON gốc; dự đoán là ước lượng trước đo, không được sửa để khớp kết quả.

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
- **W2:** threads tăng tốc cao hơn dự đoán vì `hashlib` nhả GIL khi băm khối lớn; mỗi khối của bài là 1 MiB. Process cũng nhanh hơn dự đoán, nhưng kém threads do phải khởi tạo tiến trình. Nhả GIL không tự làm một coroutine chạy song song, nên async vẫn gần tuần tự.
- **W3:** cả ba cách song song đều cao hơn dự đoán. Thời gian chờ 60 ms đủ lớn để chồng lấp yêu cầu và bù phần lớn chi phí khởi tạo process. Async và threads gần giới hạn 8 yêu cầu đồng thời; process còn tốn thêm thời gian khởi động.

Các khác biệt nhỏ quanh 1× có thể do dao động thời gian chạy. Không suy rộng một lượt matrix thành hiệu năng cho mọi quy mô task hoặc mọi máy.

## 3. Scaling W1 và định luật Amdahl

Phép đo riêng dùng 1/2/4/8 process; mốc tính speed-up là **1 process**, không phải thời gian tuần tự trong matrix.

| Process | Thời gian (s) | Speed-up | Hiệu suất |
|---:|---:|---:|---:|
| 1 | 1,3435 | 1,00× | 100,0% |
| 2 | 0,7150 | 1,88× | 93,9% |
| 4 | 0,3939 | 3,41× | 85,3% |
| 8 | 0,3302 | 4,07× | 50,9% |

Fit công thức `S(n) = 1 / (s + (1-s)/n)` bằng bình phương tối thiểu trên dạng tuyến tính `T(n)/T(1) = s + (1-s)/n`, dùng các điểm n=2,4,8. Kết quả **s = 0,0977**, tương đương **9,77%** phần tuần tự và chi phí không được giảm khi thêm process. Theo mô hình này, giới hạn tăng tốc khi n rất lớn là khoảng **10,24×**.

Đây là hệ số hiệu dụng của phép đo gồm khởi động pool và truyền task, không phải tỷ lệ chính xác của các dòng code tuần tự. Dữ liệu chỉ có 16 task, nên tăng process chịu chi phí spawn và phân phối công việc; mô hình Amdahl chỉ xấp xỉ đường đo. [Dữ liệu scaling](../../results/s2/scale_w1_processes.json) và [log tính fit](../../results/s2/logs/amdahl_fit.log) cho phép kiểm tra lại.

## 4. Chia dữ liệu cho worker

Có hai lỗi độc lập: `hash()` của chuỗi có thể khác giữa các process spawn, còn chia theo kho làm lệch tải vì số kiện mỗi kho không đều. Bản sửa dùng **toàn bộ ID kiện** và `CRC32(ID) % n`, nên mọi process chọn cùng worker cho một ID và phân tán được các kiện trong cùng kho.

| Chỉ số | Trước sửa | Sau sửa |
|---|---:|---:|
| Xử lý đúng một lần | 4.811 | 6.000 |
| Trùng | 554 | 0 |
| Thiếu | 635 | 0 |
| Imbalance | 2,2113× | 1,0233× |

Bốn worker nhận lần lượt 1.535, 1.474, 1.464 và 1.527 kiện. Imbalance là tải lớn nhất chia tải trung bình: `1535 / (6000/4) = 1,0233`, thấp hơn ngưỡng 1,25. [Kết quả ban đầu](../../results/s2/shard_initial.json) và [sau sửa](../../results/s2/shard.json) được giữ nguyên để đối chiếu.

## 5. So sánh autoscale CPU và queue

Hai policy mô phỏng cùng **seed 1819**, tải đến trong 90 giây, năng lực **8 task/giây/worker**, quyết định mỗi **5 giây**, giới hạn **1–16 worker**. Cold start **0,099377 giây** lấy từ [S1 thực đo](../../results/s1.json), không dùng fixture. Sau khi hết tải đến, mô phỏng tiếp tục đến khi xử lý hết hàng đợi.

Policy CPU có sẵn dùng ngưỡng CPU 60%. Với việc chủ yếu chờ IO, CPU mô phỏng tối đa chỉ 15%, nên policy này giữ một worker dù hàng đợi dài. Policy queue ước lượng số worker bổ sung bằng `ceil(waiting / (capacity × 5))`, rồi chọn `max(ready + starting, ready + bổ sung)`. Worker đang khởi động được giữ lại, không cộng thêm lần nữa vào nhu cầu. Khi hết hàng đợi, policy chờ ít nhất `max(10 giây, cold start)` và không còn worker khởi động trước khi giảm về một worker.

| Chỉ số | CPU (A) | Queue (B) |
|---|---:|---:|
| Task được phục vụ | 2.331 | 2.331 |
| p95 chờ (s) | 209 | 4 |
| Tỷ lệ task chờ quá 2 s | 95,97% | 12,66% |
| Worker-giây | 294 | 440 |
| Task-giây chờ vượt SLO | 237.812 | 448 |
| Chi phí theo công thức lab | 47.856,4 | 529,6 |

Chi phí tính bằng `worker-giây + 0,2 × task-giây chờ vượt 2 s`: CPU là `294 + 0,2 × 237812`; queue là `440 + 0,2 × 448`. Queue dùng nhiều worker-giây hơn nhưng giảm đáng kể phần phạt chờ. Đây là đơn vị chi phí của mô phỏng, không phải tiền thuê GPU. [CPU JSON](../../results/s2/autoscale_cpu_sim.json) và [queue JSON](../../results/s2/autoscale_queue_sim.json) chứa đầy đủ timeline.

Queue phản ứng tốt hơn khi tải tăng, nhưng **p95 vẫn vượt SLO 2 giây**. Quyết định theo chu kỳ 5 giây và chỉ tăng khi đã có backlog tạo độ trễ phản ứng; giảm về một worker cũng có thể làm xuất hiện hàng đợi mới. Cách làm giữ đơn giản theo quy mô lab, chưa bảo đảm SLO ở mọi tải.

Lượt [chạy thật 60 giây](../../results/s2/autoscale_queue_live.json) ghi nhận 1.552 yêu cầu đã bắt đầu xử lý, `unserved_at_end = 0`, p95 chờ **2,306 giây**. Runner live ghi thời gian chờ lúc task bắt đầu, không xác nhận mọi task đã hoàn tất. Lượt này dùng trace 60 giây nên không so chi phí trực tiếp với mô phỏng 90 giây. Tại bước giảm worker, timeline live có `starting` âm do runner ghi số Ready trước khi giảm và tổng worker sau khi giảm; giữ nguyên output, dùng mô phỏng để đối chiếu chi phí A/B.

## 6. Kiểm tra và tái lập

Các lệnh chính chạy từ root bằng Python trong `.venv`:

```bash
python -B run.py s2 spawn
python -B run.py s2 scale --w w1 --mode processes --ns 1,2,4,8
python -B run.py s2 shard
python -B run.py s2 autoscale --policy cpu
python -B run.py s2 autoscale --policy queue
python -B run.py s2 autoscale --policy queue --live --seconds 60
python -B run.py s2 export
python -B -m unittest discover -s submission/s2 -p 'test_s2.py' -v
python -B run.py grade
```

Matrix đã đo bằng `python -B run.py s2 matrix`; file dự đoán phải giữ nguyên khi đo lại. Các lệnh đo ghi vào tên kết quả cố định, nên cần lưu riêng kết quả cũ trước khi chạy lại để không mất bằng chứng.

Bộ kiểm tra S2 đạt **7/7**, gồm thứ tự kết quả, giới hạn async, hash giữa process và cân bằng shard; policy còn được thử trên 4 seed khác, mỗi seed với 4 mức cold start 0,1/10/25/40 giây. Bộ kiểm tra có sẵn đạt **11/11**. [Log kiểm tra](../../results/s2/logs/tests_final.log), [log kiểm tra có sẵn](../../results/s2/logs/infrastructure_tests.log) và [log chấm công khai](../../results/s2/logs/grade.log) lưu output thực tế.

Phần script S2 đạt **30/30 điểm ước tính công khai**. Kết quả này chưa thay thế seed ẩn, nhận xét và vấn đáp của TA. [s2.json](../../results/s2.json) đã xuất đủ matrix, scaling, shard, hai policy mô phỏng và lượt live bổ sung.

Nguồn khái niệm: [Python multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html), [hashlib và GIL](https://docs.python.org/3.12/library/hashlib.html), [asyncio Semaphore](https://docs.python.org/3.12/library/asyncio-sync.html), [zlib CRC32](https://docs.python.org/3.12/library/zlib.html#zlib.crc32).
