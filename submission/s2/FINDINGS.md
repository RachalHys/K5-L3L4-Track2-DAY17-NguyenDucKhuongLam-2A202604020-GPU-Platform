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

Nguồn khái niệm: [Python multiprocessing](https://docs.python.org/3.12/library/multiprocessing.html), [hashlib và GIL](https://docs.python.org/3.12/library/hashlib.html), [asyncio Semaphore](https://docs.python.org/3.12/library/asyncio-sync.html).
