# S1 — Stack môi trường GPU local

## 1. Môi trường và bằng chứng

S1 sử dụng GPU NVIDIA RTX 5060 Ti 16 GB trên Linux WSL2. Bằng chứng môi trường được tạo lúc 21:30:43 ngày 01/12/2026, GMT+7, trong [env.json](../../results/env.json). MSSV **2A202604020** được lưu tại [student.txt](../student.txt).

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Hệ điều hành | Linux 6.18.58.1-microsoft-standard-WSL2, x86_64 | `env.json`: `os`, `machine` |
| GPU / VRAM | NVIDIA GeForce RTX 5060 Ti / 16.311 MiB | `env.json`: `gpu`, `nvidia_smi.memory` |
| Compute capability | 12.0, tương ứng `sm_120` | `env.json`: `capability` |
| Driver NVIDIA | 610.88 | `env.json`: `nvidia_smi.driver` |
| CUDA của bản PyTorch | 13.0 | `env.json`: `torch_cuda` |
| cuDNN | 9.24.0; API trả về `92400` | `env.json`: `cudnn` |
| Python | 3.12.3 | `env.json`: `python` |
| PyTorch | 2.14.1+cu130 | `env.json`: `torch` |
| torchvision | 0.29.1+cu130 | Metadata gói trong `.venv` |
| NumPy / PyYAML | 2.5.5 / 6.0.4 | Metadata gói trong `.venv` |
| Quản lý môi trường | uv 0.11.33; `.venv` | Phiên bản uv và môi trường cài đặt |
| PyTorch nhận GPU | `cuda_available: true` | `env.json` |

## 2. Stack phần cứng–phần mềm

```mermaid
flowchart BT
    GPU["RTX 5060 Ti · sm_120"]
    DRIVER["Driver NVIDIA 610.88 · WSL2"]
    CUDA["CUDA build 13.0"]
    CUDNN["cuDNN 9.24.0"]
    TORCH["PyTorch 2.14.1+cu130 · Python 3.12.3"]
    VISION["torchvision 0.29.1+cu130"]
    LAB["ResNet-18 · lab/s1/pipeline.py"]
    GPU --> DRIVER --> CUDA --> TORCH --> VISION --> LAB
    CUDA --> CUDNN --> TORCH
```

Driver cung cấp quyền truy cập GPU cho CUDA; PyTorch sử dụng CUDA và cuDNN để thực thi tensor và các phép toán của mạng. torchvision cung cấp ResNet-18 cho pipeline của lab. Giá trị `torch.version.cuda` mô tả bản CUDA dùng để build PyTorch; phiên bản CUDA Toolkit cài riêng được kiểm tra bằng `nvcc --version` nếu cần.

## 3. Tương thích driver và CUDA runtime

Nếu wheel PyTorch yêu cầu CUDA vượt khả năng tương thích của driver, việc khởi tạo hoặc sử dụng GPU có thể thất bại với `cudaErrorInsufficientDriver` (35), thường được diễn đạt là `CUDA driver version is insufficient for CUDA runtime version`. Lỗi nằm ở quan hệ driver–runtime; PyTorch nhận và báo lỗi từ tầng này. [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html).

Cần đối chiếu phiên bản driver, CUDA của wheel và điều kiện tương thích do NVIDIA công bố. Runtime mới hơn không luôn đồng nghĩa phải nâng driver: minor-version compatibility cho phép một số tổ hợp trong cùng họ CUDA chạy với giới hạn tính năng. Cách xử lý là chọn wheel tương thích hoặc cập nhật driver khi cần. [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

Trên máy hiện tại, driver 610.88 và PyTorch CUDA 13.0 đã nhận GPU. Kiểm tra này xác nhận môi trường có thể sử dụng CUDA; throughput, latency và cold start sẽ được xác định bằng benchmark S1.

## 4. Image chỉ build cho sm_90 trên RTX 5060 Ti

RTX 5060 Ti có capability 12.0 (`sm_120`). Nếu image chỉ chứa cubin `sm_90`, không kèm PTX hoặc cubin tương thích, kernel không chạy được trên GPU này vì cubin không tương thích qua major capability 9 sang 12. [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Lỗi có thể xuất hiện khi gọi kernel với `cudaErrorNoKernelImageForDevice` (209), thường có thông báo `no kernel image is available for execution on the device`. [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html).

Nếu image còn chứa PTX thông thường như `compute_90`, driver có thể JIT sang mã phù hợp khi đáp ứng điều kiện tương thích. PTX chuyên biệt như `compute_90a` không có bảo đảm này. Vì vậy, cần kiểm tra mã GPU thực sự đi kèm image, gồm cả thư viện và extension. [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Bản PyTorch đang dùng có `sm_120` trong danh sách kiến trúc hỗ trợ, phù hợp với capability của máy.

## 5. Kiểm tra và tái lập

Các lệnh sau chạy tại root repo, đọc cấu hình hiện tại và không ghi đè bằng chứng đã lưu:

```bash
source .venv/bin/activate
uv --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -B - <<'PY'
import sys
import torch
from importlib.metadata import version

print("Python:", sys.version.split()[0])
for package in ("torch", "torchvision", "numpy", "PyYAML"):
    print(package, version(package))
print("CUDA build:", torch.version.cuda)
print("cuDNN API value:", torch.backends.cudnn.version())
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Compute capability:", torch.cuda.get_device_capability(0))
    print("Compiled architectures:", torch.cuda.get_arch_list())
PY
```

Lệnh cài đặt môi trường được lưu trong [AGENTS.md](../../AGENTS.md). [local.json](../../results/local.json) ghi nhận Python, spawn và IO cục bộ đều đạt; harness gợi ý 8 worker cho bước chuẩn bị S2.
