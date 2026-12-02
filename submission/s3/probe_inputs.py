"""Check valid, high-detail JPEG inputs against the original smooth fixtures.

Run .venv/bin/python -B submission/s3/probe_inputs.py from the repository root.
Noise images exercise decode cost; they are not parcel images or accuracy data.
"""
import argparse
import io
import json
import os
from pathlib import Path
import time

from measure_serving import ROOT, Image, decode, digest, fingerprint, measure, np, pipeline, torch
from probe_load import probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/s3/input_sensitivity.json")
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
    rng = np.random.default_rng(17)
    payloads = []
    for _ in range(16):
        pixels = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
        payloads.append(buffer.getvalue())
    assert max(map(len, payloads)) <= 1048576

    def cpu_path(payload):
        return pipeline.infer_step(model, decode(payload)).argmax(1).item()

    out = {"time": time.time(), "fingerprint": fingerprint(),
           "script_sha256": digest(Path(__file__)),
           "measurement_helper_sha256": digest(Path(__file__).with_name("measure_serving.py")),
           "load_helper_sha256": digest(Path(__file__).with_name("probe_load.py")),
           "checkpoint_sha256": digest(checkpoint), "logical_cpu": cpu,
           "input": {"source": "seed17 random pixels, JPEG quality90; decode stress only",
                     "width": 1280, "height": 720, "mean_bytes": float(np.mean(list(map(len, payloads)))),
                     "max_bytes": max(map(len, payloads))}}
    out["cpu_preprocess"], _ = measure(decode, payloads)
    out["cpu_local_path"], _ = measure(cpu_path, payloads)
    for key in ("cpu_preprocess", "cpu_local_path"):
        r = out[key]
        print(f"{key}: min-round {r['min_round_rps']:.2f} req/s; "
              f"mean {r['mean_s']*1000:.3f} ms; p95 {r['p95_s']*1000:.3f} ms", flush=True)
    out["load"] = [probe(model, payloads, rate) for rate in (20, 60)]
    for r in out["load"]:
        print(f"{r['rps']} req/s: completed {r['completed']}/{r['attempted']}; "
              f"expired {r['expired']}; rejected {r['rejected_full']}; "
              f"p95 {r['p95_local_s']*1000:.2f} ms")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(out, stream, indent=2)
        stream.write("\n")
    print("Input mean/max bytes:", out["input"]["mean_bytes"], out["input"]["max_bytes"])
    print("Saved", args.output)


if __name__ == "__main__":
    main()
