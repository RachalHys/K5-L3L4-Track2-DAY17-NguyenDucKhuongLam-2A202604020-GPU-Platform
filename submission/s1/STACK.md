# S1 — Stack môi trường GPU local

## 1. Môi trường thực hành

CP1 kiểm tra môi trường cho S1 và S2 trên cùng máy Linux WSL2. S1 dùng GPU NVIDIA RTX 5060 Ti 16 GB; MSSV **2A202604020** được lưu tại [student.txt](../student.txt). Cấu hình dưới đây đối chiếu với [env.json](../../results/env.json), tạo lúc 21:30:43 ngày 01/12/2026, GMT+7.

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

## 2. Các tầng phần cứng–phần mềm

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

Driver cho phép CUDA truy cập GPU. PyTorch dùng CUDA và cuDNN để tính toán, còn torchvision cung cấp ResNet-18 cho pipeline. `torch.version.cuda` cho biết phiên bản CUDA dùng để build PyTorch; nếu có CUDA Toolkit cài riêng, phiên bản của bộ công cụ được kiểm tra bằng `nvcc --version`.

## 3. Khi CUDA của wheel vượt khả năng driver

Nếu wheel PyTorch yêu cầu CUDA vượt khả năng tương thích của driver, việc khởi tạo hoặc sử dụng GPU có thể thất bại với `cudaErrorInsufficientDriver` (35), thường được diễn đạt là `CUDA driver version is insufficient for CUDA runtime version`. Lỗi nằm ở quan hệ driver–runtime; PyTorch nhận và báo lỗi từ tầng này. [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html).

Cách xử lý là đối chiếu driver với CUDA của wheel, rồi chọn wheel phù hợp hoặc cập nhật driver. Cần xét cả cơ chế tương thích phiên bản phụ (minor-version compatibility): một số runtime mới hơn trong cùng họ CUDA vẫn chạy được, với giới hạn tính năng do NVIDIA quy định. [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html).

Trên máy thực hành, driver 610.88 và PyTorch CUDA 13.0 đã nhận GPU. Tốc độ suy luận, độ trễ và cold start được đo riêng trong S1 và lưu tại [s1.json](../../results/s1.json).

## 4. Image chỉ có mã GPU sm_90 trên RTX 5060 Ti

RTX 5060 Ti có capability 12.0 (`sm_120`). Nếu image chỉ chứa cubin `sm_90`, không kèm PTX hoặc cubin tương thích, kernel không chạy được trên GPU này vì cubin không tương thích khi đổi phiên bản chính của compute capability từ 9 sang 12. [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Lỗi có thể xuất hiện khi gọi kernel với `cudaErrorNoKernelImageForDevice` (209), thường có thông báo `no kernel image is available for execution on the device`. [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html).

Nếu image kèm PTX thông thường như `compute_90`, driver có thể biên dịch tại thời điểm chạy (JIT) sang mã phù hợp khi đáp ứng điều kiện tương thích. PTX chuyên biệt như `compute_90a` không có bảo đảm này. Vì vậy, cần kiểm tra cả mã GPU trong các thư viện và extension đi kèm image. [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).

Bản PyTorch đang dùng có `sm_120` trong danh sách kiến trúc hỗ trợ, phù hợp với capability của máy.

## 5. Cài đặt và kiểm tra môi trường

Môi trường local dùng Python 3.12 và uv. Các lệnh cài đặt đã sử dụng tại root repo:

```bash
uv venv --python /usr/bin/python3 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
```

Để đọc cấu hình hiện tại mà không ghi đè bằng chứng đã lưu:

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

[local.json](../../results/local.json) ghi nhận Python, spawn và IO cục bộ đều đạt. S2 chọn 8 worker theo gợi ý này, lưu dự đoán trước khi đo matrix; kết quả và phân tích nằm trong [FINDINGS.md](../s2/FINDINGS.md). S2 chỉ dùng CPU và thư viện chuẩn, không cài thêm gói.

## 6. Bằng chứng thực thi S1

[Baseline](../../results/s1/bench_baseline.json) và [cấu hình được chọn](../../results/s1/bench_conv_bn_fusion.json) đều chạy trên CUDA, khớp 100% với tham chiếu FP32 dùng cùng trọng số. [Profile cấu hình cuối](../../results/s1/profile_conv_bn_fusion_summary.json) xác nhận bộ đo chuẩn xử lý được ảnh uint8 và chuẩn hóa trong model. Kết quả tối ưu được phân tích trong [OPTIMISE.md](OPTIMISE.md).
