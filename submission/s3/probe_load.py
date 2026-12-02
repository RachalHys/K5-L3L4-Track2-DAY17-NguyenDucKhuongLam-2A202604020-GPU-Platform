"""Probe a real bounded local CPU worker at 20/60/150 requests/s, without HTTP.

Run from repo root: .venv/bin/python -B submission/s3/probe_load.py
Existing result files are never overwritten; use --output for a new run.
"""
import argparse
import io
import json
import os
from pathlib import Path
import queue
import threading
import time

from measure_serving import ROOT, decode, digest, fingerprint, np, pipeline, torch, Image


def probe(model, payloads, rps, seconds=10):
    jobs = queue.Queue(maxsize=32)
    latencies, waits = [], []
    expired = rejected = 0

    def work():
        nonlocal expired
        while True:
            item = jobs.get()
            try:
                if item is None:
                    return
                arrival, payload = item
                waiting = time.perf_counter() - arrival
                if waiting > 0.250:
                    expired += 1
                    continue
                pipeline.infer_step(model, decode(payload)).argmax(1).item()
                waits.append(waiting)
                latencies.append(time.perf_counter() - arrival)
            finally:
                jobs.task_done()

    worker = threading.Thread(target=work)
    worker.start()
    start = time.perf_counter()
    for i in range(rps * seconds):
        arrival = start + i / rps
        time.sleep(max(0, arrival - time.perf_counter()))
        try:
            jobs.put_nowait((arrival, payloads[i % len(payloads)]))
        except queue.Full:
            rejected += 1
    jobs.join()
    wall = time.perf_counter() - start
    jobs.put(None)
    worker.join()
    return {
        "rps": rps, "arrival_seconds": seconds, "attempted": rps * seconds,
        "completed": len(latencies), "expired": expired, "rejected_full": rejected,
        "wall_s": wall, "completed_rps": len(latencies) / wall,
        "p95_local_s": float(np.percentile(latencies, 95)),
        "p95_wait_s": float(np.percentile(waits, 95)),
        "response_s": latencies, "wait_s": waits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/s3/load_local.json")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Output already exists; choose a new --output path.")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    checkpoint = ROOT / "results/s1/ckpt_conv_bn_fusion.pt"
    model = pipeline.build_model()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = pipeline.prepare_for_inference(model, torch.device("cpu"))
    payloads = []
    with np.load(ROOT / "data/cifar10k.npz") as data:
        for image in data["x_test"][:64]:
            stream = io.BytesIO()
            Image.fromarray(image).resize((1280, 720), Image.Resampling.BILINEAR).save(
                stream, format="JPEG", quality=90)
            payloads.append(stream.getvalue())
    for payload in payloads[:16]:
        pipeline.infer_step(model, decode(payload)).argmax(1).item()
    out = {"time": time.time(), "fingerprint": fingerprint(),
           "script_sha256": digest(Path(__file__)),
           "helper_sha256": digest(Path(__file__).with_name("measure_serving.py")),
           "checkpoint_sha256": digest(checkpoint), "logical_cpu": cpu,
           "queue_limit": 32, "ttl_s": 0.250, "scenarios": []}
    for rps in (20, 60, 150):
        result = probe(model, payloads, rps)
        out["scenarios"].append(result)
        print(f"{rps} req/s: completed {result['completed']}/{result['attempted']}, "
              f"expired {result['expired']}, rejected {result['rejected_full']}, "
              f"p95 local {1000*result['p95_local_s']:.2f} ms", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2)
        stream.write("\n")
    print("Saved", args.output)


if __name__ == "__main__":
    main()
