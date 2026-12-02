"""Measure the local one-image path; does not start an HTTP or Kubernetes service.

Run from the repository root with .venv/bin/python -B submission/s3/measure_serving.py.
Use --output with a new filename for another run; existing results are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from PIL import Image
import torch

from lab.common import fingerprint
from lab.s1 import pipeline


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decode(payload):
    with Image.open(io.BytesIO(payload)) as image:
        image = image.convert("RGB").resize((pipeline.IMAGE_SIZE,) * 2, Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).unsqueeze(0)


def measure(fn, items, rounds=5):
    for item in items[:16]:
        fn(item)
    times, throughputs, predictions = [], [], []
    for _ in range(rounds):
        start_round = time.perf_counter()
        for item in items:
            start = time.perf_counter()
            value = fn(item)
            times.append(time.perf_counter() - start)
            if isinstance(value, int):
                predictions.append(value)
        throughputs.append(len(items) / (time.perf_counter() - start_round))
    return {
        "requests": len(times),
        "mean_s": float(np.mean(times)),
        "p95_s": float(np.percentile(times, 95)),
        "min_round_rps": min(throughputs),
        "round_rps": throughputs,
        "request_s": times,
    }, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/s3/serving_local.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new --output path.")
    if not torch.cuda.is_available():
        raise SystemExit("This measurement requires the local CUDA GPU.")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)

    data_path = ROOT / "data/cifar10k.npz"
    checkpoint = ROOT / "results/s1/ckpt_conv_bn_fusion.pt"
    payloads = []
    with np.load(data_path) as data:
        for image in data["x_test"][:64]:
            buffer = io.BytesIO()
            Image.fromarray(image).resize((1280, 720), Image.Resampling.BILINEAR).save(
                buffer, format="JPEG", quality=90)
            payloads.append(buffer.getvalue())
    tensors = [decode(payload) for payload in payloads]

    cold_start = time.perf_counter()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    gpu_model = pipeline.build_model()
    gpu_model.load_state_dict(state)
    gpu_model = pipeline.prepare_for_inference(gpu_model, torch.device("cuda"))
    pipeline.infer_step(gpu_model, tensors[0].to("cuda"))
    torch.cuda.synchronize()
    cold_s = time.perf_counter() - cold_start
    cpu_model = pipeline.build_model()
    cpu_model.load_state_dict(state)
    cpu_model = pipeline.prepare_for_inference(cpu_model, torch.device("cpu"))

    def gpu_infer(tensor):
        label = pipeline.infer_step(gpu_model, tensor.to("cuda")).argmax(1).item()
        torch.cuda.synchronize()
        return label

    def gpu_path(payload):
        return gpu_infer(decode(payload))

    def cpu_infer(tensor):
        return pipeline.infer_step(cpu_model, tensor).argmax(1).item()

    def cpu_path(payload):
        return cpu_infer(decode(payload))

    out = {
        "time": time.time(), "fingerprint": fingerprint(),
        "script_sha256": digest(Path(__file__)),
        "pipeline_sha256": digest(ROOT / "lab/s1/pipeline.py"),
        "checkpoint_sha256": digest(checkpoint), "data_sha256": digest(data_path),
        "input": {"source": "first 64 CIFAR-10 test images, upscaled JPEG fixtures",
                  "width": 1280, "height": 720, "quality": 90,
                  "mean_bytes": float(np.mean([len(x) for x in payloads])),
                  "max_bytes": max(map(len, payloads)), "batch": 1},
        "cpu": {"logical_cpu": cpu, "torch_threads": 1},
        "model_cold_s": cold_s,
    }
    out["cpu_preprocess"], _ = measure(decode, payloads)
    out["cpu_infer"], _ = measure(cpu_infer, tensors)
    out["gpu_infer"], _ = measure(gpu_infer, tensors)
    out["gpu_local_path"], gpu_labels = measure(gpu_path, payloads)
    out["cpu_local_path"], cpu_labels = measure(cpu_path, payloads)
    out["cpu_gpu_label_agreement"] = sum(a == b for a, b in zip(gpu_labels, cpu_labels)) / len(gpu_labels)
    out["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    out["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(out, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for name in ("cpu_preprocess", "cpu_infer", "gpu_infer", "gpu_local_path", "cpu_local_path"):
        r = out[name]
        print(f"{name}: min-round {r['min_round_rps']:.2f} req/s; "
              f"mean {r['mean_s']*1000:.3f} ms; p95 {r['p95_s']*1000:.3f} ms")
    print(f"Model cold {cold_s:.3f} s; CPU/GPU labels agree {out['cpu_gpu_label_agreement']:.2%}")
    print("Saved", args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output)


if __name__ == "__main__":
    main()
