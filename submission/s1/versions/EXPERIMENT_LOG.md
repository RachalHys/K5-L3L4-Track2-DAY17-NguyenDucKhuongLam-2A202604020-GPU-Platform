# S1 — Đo và tối ưu pipeline GPU

## Phương pháp

Đo trên RTX 5060 Ti bằng benchmark chuẩn của lab, dùng cùng dữ liệu, seed và môi trường. Baseline và profile được thu trước khi thay đổi pipeline. Mỗi tag lưu một bản source tại `versions/<tag>/pipeline.py`; benchmark giữ SHA của source tương ứng. Log chạy nằm trong `results/s1/logs/` ở root repo.

## Baseline

Pipeline gốc: batch train/inference 16, `num_workers=0`, tiền xử lý PIL trên CPU, FP32. Baseline hợp lệ trên CUDA: train 1.224,22 ảnh/s; inference 3.819,14 ảnh/s; p95 2,156 ms; agreement 1,000. Profile baseline: chờ dữ liệu 2,8 ms, truyền + tính 16,8 ms mỗi bước (median).
