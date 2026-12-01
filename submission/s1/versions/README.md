# Phiên bản mã nguồn S1

Mỗi tag giữ mã nguồn và kết quả đo tương ứng. SHA-256 được đối chiếu với `config.pipeline_sha` trong JSON; baseline khớp commit chuẩn bị `60ca204`.

| Tag | Tag cha | Thay đổi | SHA-256 (16 ký tự đầu) | Mã nguồn |
|---|---|---|---|---|
| [baseline](../../../results/s1/bench_baseline.json) | — | Pipeline gốc; batch 16/16, FP32, chuẩn hóa trên CPU | `39106c29a962b173` | [pipeline.py](baseline/pipeline.py) |
| [amp](../../../results/s1/bench_amp.json) | baseline | AMP FP16 và GradScaler; giữ batch và bố trí bộ nhớ | `8d31f01c73800aef` | [pipeline.py](amp/pipeline.py) |
| [channels_last](../../../results/s1/bench_channels_last.json) | amp | Bố trí model và ảnh đầu vào theo channels_last | `6ae924a50b8209ae` | [pipeline.py](channels_last/pipeline.py) |
| [infer_half](../../../results/s1/bench_infer_half.json) | channels_last | Chuyển trọng số suy luận sang FP16 một lần | `f3dcc351571d6dc7` | [pipeline.py](infer_half/pipeline.py) |

Mã nguồn tại mốc này: `infer_half`. [Nhật ký thí nghiệm](EXPERIMENT_LOG.md) lưu nhận định và kết quả theo thứ tự thực hiện.
