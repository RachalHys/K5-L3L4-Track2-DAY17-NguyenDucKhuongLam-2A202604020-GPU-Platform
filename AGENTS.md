# Local lab workflow

- Run commands from this repository root in Linux/WSL. Use `.venv/bin/python`,
  or activate `.venv` before using the `python` commands in the lab guide.
- The local environment uses Python 3.12 and `uv`; system Python has no `pip`.
  Recreate it with:

  ```bash
  uv venv --python /usr/bin/python3 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
  ```

- Local hardware is an NVIDIA RTX 5060 Ti (Blackwell). Verify actual CUDA
  operations after installing PyTorch; `nvidia-smi` alone is insufficient.
- Environment/data preparation commands are:

  ```bash
  .venv/bin/python run.py check env
  .venv/bin/python run.py check local
  .venv/bin/python run.py s1 data
  sha256sum -c FROZEN.sha256
  ```

- Read `RULES.md` before lab work. Preserve FROZEN files and measuring/grading
  infrastructure. Do not hand-edit generated results.
- Keep the same confirmed MSSV in `submission/student.txt` across environments.
  The student must write and commit S2 predictions before running the matrix.
- After data preparation succeeds, `data/raw/` is disposable. Preserve
  `data/cifar10k.npz`, `.venv`, and the CLI-generated environment evidence in
  `results/env.json` and `results/local.json` when cleaning setup artifacts.
- Follow the user's current authorization for drafting and editing reports.
  Use professional, neutral, concise Vietnamese, the required report structure,
  and actual evidence. Keep the AI tool/purpose disclosure to one short sentence;
  omit conversational history, per-task AI attribution and approval narratives.
  Mark missing results accurately and never invent measurements or provenance.
- Use Vietnamese for explanations while retaining API names and experiment tags.
  Keep the individual report focused on results and decisions; put per-run
  analysis and timing definitions in OPTIMISE, and setup commands in STACK.
  Explain implementation in prose in the report and FINDINGS; include code only
  when the lab requires it. Retain required equations and numerical evidence.
  Preserve the original experiment journal and raw logs during editorial work.
- The confirmed student name is Nguyễn Đức Khương Lam; use the existing
  `2A202604020_NguyenDucKhuongLam.md` report filename.

- S1 may transport PIL-resized uint8 images. Keep normalization in the model
  forward path: the frozen profiler calls the model directly, bypassing the
  student's train/infer step helpers. Preserve ResNet-18 training state_dict
  compatibility; eval fusion belongs after checkpoint loading in
  prepare_for_inference.
- Preserve per-tag pipeline snapshots under `submission/s1/versions/` and verify
  their SHA-256 prefixes against `config.pipeline_sha` before interpreting runs.
  Do not overwrite recorded benchmark tags when repeating a measurement.

- Profiler stdout logs contain intentional alignment whitespace. Preserve raw
  `results/s1/logs/*.log` and `results/s2/logs/*.log` bytes; exclude these logs
  from whitespace-only checks instead of trimming measured output for commits.

- S2 predictions are committed before measurements; preserve their bytes and mtime.
  The matrix uses 8 workers; scaling 1/2/4/8 is a separate experiment. CLI output
  paths are fixed, so archive old raw evidence before repeating a measurement.
- S2 uses standard-library spawn pools, ordered/bounded async, full parcel IDs
  with CRC32, and a short queue policy. Keep policy_cpu unchanged. The sim's
  Obs.running counts service within a time step; live counts active tasks.
- Validate S2 with unittest discovery under `submission/s2` (`test_s2.py`),
  the official CLI, and `sha256sum -c FROZEN.sha256`.
  Simulated cost comparisons require the same trace and cold start. Live served
  counts task starts; its scale-down timeline can show negative starting because
  ready is sampled before resizing. Preserve the frozen runner and raw output.

- S3 uses the lab-provided LogiX-VN parcel-image classification topic and
  original S1 model outputs. Keep eight explanations in
  `submission/s3/DESIGN.md`, quantities in `design.yaml`, and three manifests.
  This is a design submission, not a deployed service.
  The measured batch-1 path supports two CPU tiers at the assumed 20 req/s;
  GPU is a cost/performance alternative. Do not turn assumed traffic, prices,
  Pod cold starts, HTTP readiness behavior or CIFAR-10 labels into measured
  production claims. Measurement scope and prerequisites are in MEASUREMENTS.
  Keep the sorting-station workflow within the Day17 topic. Earlier labs are
  background only; omit their content and references from S3 and the report.
- S3 checks: `.venv/bin/python -B run.py s3 check` and
  `.venv/bin/python -B submission/s3/validate.py`. Extra measurements refuse
  to overwrite existing JSON. Preserve S1/S2 measurements and prediction bytes.
