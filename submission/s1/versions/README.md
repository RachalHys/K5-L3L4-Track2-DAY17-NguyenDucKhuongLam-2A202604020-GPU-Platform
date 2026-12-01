# Phiên bản mã nguồn S1

Mỗi tag giữ mã nguồn và kết quả đo tương ứng. SHA-256 được đối chiếu với `config.pipeline_sha` trong JSON; baseline khớp commit chuẩn bị `60ca204`.

| Tag | Tag cha | Thay đổi | SHA-256 (16 ký tự đầu) | Mã nguồn |
|---|---|---|---|---|
| [baseline](../../../results/s1/bench_baseline.json) | — | Pipeline gốc; batch 16/16, FP32, chuẩn hóa trên CPU | `39106c29a962b173` | [pipeline.py](baseline/pipeline.py) |
| [amp](../../../results/s1/bench_amp.json) | baseline | AMP FP16 và GradScaler; giữ batch và bố trí bộ nhớ | `8d31f01c73800aef` | [pipeline.py](amp/pipeline.py) |
| [channels_last](../../../results/s1/bench_channels_last.json) | amp | Bố trí model và ảnh đầu vào theo channels_last | `6ae924a50b8209ae` | [pipeline.py](channels_last/pipeline.py) |
| [infer_half](../../../results/s1/bench_infer_half.json) | channels_last | Chuyển trọng số suy luận sang FP16 một lần | `f3dcc351571d6dc7` | [pipeline.py](infer_half/pipeline.py) |
| [train_batch64](../../../results/s1/bench_train_batch64.json) | infer_half | Batch train 16 → 64 | `eaa31f4ebdc5f6d4` | [pipeline.py](train_batch64/pipeline.py) |
| [infer_batch64](../../../results/s1/bench_infer_batch64.json) | train_batch64 | Batch inference 16 → 64 | `b6bf15e07c049aac` | [pipeline.py](infer_batch64/pipeline.py) |
| [gpu_normalize](../../../results/s1/bench_gpu_normalize.json) | infer_batch64 | Chuẩn hóa trên GPU, truyền ảnh uint8 | `905afcda48a83860` | [pipeline.py](gpu_normalize/pipeline.py) |
| [model_input](../../../results/s1/bench_model_input.json) | gpu_normalize | Đưa chuẩn hóa vào forward pre-hook | `37d5bbf6e03d8071` | [pipeline.py](model_input/pipeline.py) |
| [input_forward](../../../results/s1/bench_input_forward.json) | model_input | Thay pre-hook bằng forward của ResNet-18 | `89d4174161779d15` | [pipeline.py](input_forward/pipeline.py) |
| [pinned_transfer](../../../results/s1/bench_pinned_transfer.json) | input_forward | Bộ nhớ ghim và truyền non_blocking | `f8f821c79180efb6` | [pipeline.py](pinned_transfer/pipeline.py) |
| [train_pinned](../../../results/s1/bench_train_pinned.json) | pinned_transfer | Tắt riêng pin_memory suy luận, giữ cho train | `18c6bd08ed278c4c` | [pipeline.py](train_pinned/pipeline.py) |
| [conv_bn_fusion](../../../results/s1/bench_conv_bn_fusion.json) | train_pinned | Gộp Conv+BatchNorm ở eval trước FP16 | `5e98a3a1f03d2406` | [pipeline.py](conv_bn_fusion/pipeline.py) |

Mã nguồn tại mốc này: `conv_bn_fusion`. [Nhật ký thí nghiệm](EXPERIMENT_LOG.md) lưu nhận định và kết quả theo thứ tự thực hiện.
