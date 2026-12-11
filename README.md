# 262RCOSE45700

# PyTorch Eager vs Compile Mode on the Furiosa RNGD NPU

2026 실전SW프로젝트 — industry project with Furiosa AI.

We compare PyTorch **Eager mode** and **Compile mode** (`torch.compile` with the
Furiosa backend) for inference on the **Furiosa RNGD NPU**. For each model and
batch size we check that both modes produce matching outputs, then measure how
much faster Compile mode is.

**Workloads:** SmallCNN, modified (chunked) ResNet-18, an attention core,
and pretrained GPT-2.

📊 **Dashboard:** https://nuramirahalya.github.io/262RCOSE45700/

---

## Current Status (updated 2026-12-11)

| Area | Status | Evidence |
|---|---|---|
| Environment and BF16 operations | ✅ Working | `results/2026-10-27/` |
| SmallCNN correctness, batches 1/4/8/16 (CPU fallback off) | ✅ 60/60 comparisons pass | `results/2026-11-09/smallcnn_*` |
| Original ResNet-18 on NPU Compile | ❌ Compiler error on 512-channel convolutions | `results/2026-10-27/conv512.log` |
| Modified (chunked) ResNet-18, batch 1 | ✅ 15/15 comparisons pass | `results/2026-11-09/resnet_multi_input*` |
| Modified ResNet-18, batch 4 | ❌ `insufficient sequencer entries: required 9` (known issue, confirmed by mentor 11/20) | `results/2026-11-09/resnet_batch4.log` |
| SmallCNN + ResNet-18 repeated benchmark (5 fresh processes) | ✅ Done 11/19 | `results/2026-11-19/repeated-*` |
| Attention core correctness, seq 64/128 | ✅ 30/30 comparisons pass | `results/2026-11-23/` |
| Attention core repeated benchmark | ✅ Done 11/26 | `results/2026-11-26/` |
| First-call latency, compiler cache disabled (SmallCNN batch 1) | ✅ Done 12/10, 5 alternating fresh-process pairs | `results/2026-12-10/first-call-repeated-kz5UJI/` |
| SmallCNN 1 / 2 / 4 PE comparison (SDK 2026.6.0b0) | ✅ Done 12/8, 3 fresh processes per PE | `results/2026-12-08/smallcnn_pe_summary_2026-12-08.md` |
| Profiling on the NPU (SmallCNN, GPT-2) | 🟡 Traces captured; SmallCNN device timestamps unreliable (missing events, `invalid trace reference time`) | `results/2026-12-08/profiles_2026.6.0b0/`, `results/2026-12-10/profiles_transformers515/` |
| GPT-2 (pretrained) execution, Eager and Compile | ✅ Runs with CPU fallback off | `results/2026-12-02/` |
| GPT-2 warm benchmark, SDK 4 (batch 1, seq 64) | ✅ Done 12/3 | `results/2026-12-03/` |
| GPT-2 slowdown on SDK 6 + transformers 4.57.1 | ✅ Resolved by upgrading to transformers 5.15.0 (Compile 1,809 ms → 4.2 ms) | `results/2026-12-08/gpt2_unprofiled_probe_*`, `results/2026-12-10/gpt2_unprofiled_probe_*` |
| GPT-2 final study, SDK 6 (3 processes × 5 inputs) | ✅ Done 12/10 | `results/2026-12-10/gpt2_transformers515_*/report.md` |
| GPT-2 numerical acceptance | 🟡 Not assigned: raw logits fail rtol/atol 0.01; Compile-vs-Eager top-1 agreement 93.8–98.4% | `results/2026-12-10/gpt2_direct_check_*.json` |
| Memory usage | ⬜ Not measured (out of scope this semester) | — |

---

## Results

All results: BF16, CPU fallback disabled. Unless stated otherwise, timings are
warm calls only (compilation excluded) and include copying the output to the CPU.

> **Two software environments.** Results up to 12/3 use SDK 2026.4.0 (PyTorch 2.10.0).
> Results from 12/8 use SDK 2026.6.0b0 (PyTorch 2.14.1) with the PE count fixed
> explicitly. Numbers from the two environments are not directly comparable.
> See [Project Environment](#project-environment).

### SDK 2026.4.0

**SmallCNN and modified ResNet-18** — 5 fresh processes × 50 timed calls (11/19)

| Model | Batch | Eager (ms) | Compile (ms) | Speedup | Run-mean CV |
|---|---:|---:|---:|---:|---:|
| ResNet-18 (chunked) | 1 | 11.955 | 6.265 | 1.91× | ≤ 1.22% |
| SmallCNN | 1 | 0.878 | 0.426 | 2.06× | ≤ 1.18% |
| SmallCNN | 4 | 1.181 | 0.646 | 1.83× | ≤ 0.89% |
| SmallCNN | 8 | 1.812 | 1.100 | 1.65× | ≤ 1.08% |
| SmallCNN | 16 | 2.906 | 1.979 | 1.47× | ≤ 1.03% |

ResNet-18 throughput: 83.7 → 159.6 images/s.

**Attention core** — batch 1, 4 heads, head dim 64; 5 fresh processes × 50 timed calls (11/26)

| Sequence | Eager (ms) | Compile (ms) | Speedup | Run-mean CV |
|---:|---:|---:|---:|---:|
| 64 | 0.462 | 0.180 | 2.57× | ≤ 1.28% |
| 128 | 0.456 | 0.182 | 2.51× | ≤ 3.08% |

**GPT-2** — batch 1, seq 64, five fixed inputs, transformers 4.57.1; 3 rounds × 50 timed calls in one process (12/3)

| | Eager (ms) | Compile (ms) | Speedup |
|---|---:|---:|---:|
| All 750 + 750 timings | 32.727 | 2.897 | 11.30× |

**First call with the compiler cache disabled** — SmallCNN batch 1; 5 pairs of fresh processes, mode order alternating (12/10)

| Metric (median of 5) | Eager | Compile |
|---|---:|---:|
| Time through first output | 2,768 ms | 730 ms |
| Warm mean | 0.901 ms | 0.428 ms |

Compile broke even on request 1 in all five pairs, and all ten runs passed the
CPU-reference check. The first Eager call is also slow (≈2.8 s), so on this NPU
Eager is not a zero-overhead baseline. For Compile, time through first output
includes the `torch.compile(...)` setup call (≈139 ms) and the first call
(≈588 ms). Details: [results/2026-12-10/README.md](results/2026-12-10/README.md).

### SDK 2026.6.0b0

**PE configurations** — SmallCNN batch 1; 3 fresh processes per PE × 50 timed calls (12/8)

| PEs | Eager (ms) | Compile (ms) | Speedup |
|---:|---:|---:|---:|
| 1 | 1.312 ± 0.009 | 1.025 ± 0.003 | 1.28× |
| 2 | 0.994 ± 0.012 | 0.767 ± 0.001 | 1.30× |
| 4 | 0.959 ± 0.119 | 0.539 ± 0.004 | 1.78× |

± is the sample SD of the 3 process means; speedup is the ratio of aggregate means.
4-PE Eager trial 3 was slower than the others (Eager CV 12.4%); all trials are kept.
Compile CV is below 0.7% for every PE setting.
Details: [results/2026-12-08/smallcnn_pe_summary_2026-12-08.md](results/2026-12-08/smallcnn_pe_summary_2026-12-08.md).

**GPT-2 final study** — batch 1, seq 64, 1 PE, transformers 5.15.0; 3 fresh processes per mode × 5 inputs × 50 timed calls (12/10)

| Input | Eager (ms) | Compile (ms) | Eager / Compile |
|---|---:|---:|---:|
| campus | 138.201 ± 0.166 | 4.215 ± 0.027 | 32.79× |
| cooking | 138.257 ± 0.049 | 4.239 ± 0.027 | 32.62× |
| original_diagnostic | 138.384 ± 0.120 | 4.283 ± 0.023 | 32.31× |
| science | 138.230 ± 0.069 | 4.252 ± 0.019 | 32.51× |
| travel | 138.202 ± 0.095 | 4.259 ± 0.040 | 32.45× |

Each cell has 150 timings. Numerical acceptance is not assigned; see
[experiments/gpt2/README.md](experiments/gpt2/README.md) and
[report.md](results/2026-12-10/gpt2_transformers515_20261210T092538874102Z/report.md).

> **Why the GPT-2 ratio changed from 11× to 32×.** From SDK 4 to SDK 6, Eager went from
> 32.7 ms to 138.2 ms and Compile went from 2.9 ms to 4.2 ms. The larger ratio comes mainly
> from Eager getting slower, not from Compile getting faster. The environment change touched
> PyTorch, furiosa-torch and transformers at once, so the cause is not isolated.

> **GPT-2 slowdown with transformers 4.57.1.** On SDK 6 with transformers 4.57.1, a short
> diagnostic gave Eager 138.5 ms and Compile **1,809.6 ms**. After upgrading to
> transformers 5.15.0 (prepared-mask rewrite checked on CPU), the same diagnostic gave
> Compile **4.2 ms**. The final study above uses transformers 5.15.0.

### Profiling

Both SmallCNN and GPT-2 were profiled at 1 PE after 10 warm-up calls (3 profiled warm
iterations per mode).

- SmallCNN: each warm call has **8 `Stream::launch` events in Eager and 1 in Compile**.
  This supports the explanation that Compile wins by fusing many small launches into one.
- SmallCNN device events are partly missing, and some device timestamps come before their
  host launches (`invalid trace reference time`). **NPU busy/idle percentages are not
  computed.** Raw traces are kept for the mentor to investigate.
- GPT-2 traces contain NPU task records. Profiler wall times are not benchmark latencies.

Details: [experiments/profiling/README_SDK6_20261208.md](experiments/profiling/README_SDK6_20261208.md).

### Observations

- Compile mode is faster for every workload, batch size and PE setting tested.
- For SmallCNN, the speedup shrinks as batch size grows (2.06× → 1.47×).
- With the cache disabled, Compile reaches its first output faster than Eager, so it pays
  off from the first request (SmallCNN batch 1).
- More PEs help Compile most: Compile latency drops 47% from 1 to 4 PEs (SmallCNN).
- GPT-2 shows the largest gap, consistent with Eager launching many small operations one
  at a time (see profiling launch counts).
- Library versions matter: the same GPT-2 model ran ≈430× slower in Compile with
  transformers 4.57.1 than with 5.15.0 on SDK 6.

> The October 27 SmallCNN numbers that used to be here were measured
> without disabling CPU fallback and have been replaced by the 11/19 results.

---

## Project Environment

| Component | SDK 4 environment (10/27–12/3, 12/10 first-call) | SDK 6 environment (12/8–) |
|---|---|---|
| Hardware | Furiosa RNGD NPU (provided server) | Furiosa RNGD NPU (provided server) |
| Python | 3.12.3 | 3.12.3 |
| PyTorch | 2.10.0+cpu | 2.14.1 (`+cu130` build label; device is `furiosa:0`) |
| torchvision | 0.25.0+cpu | 0.29.2 |
| furiosa-torch | 2026.4.0 | 2026.6.0b0 |
| transformers (GPT-2 only) | 4.57.1 | 4.57.1 (12/8) → 5.15.0 (12/10) |
| PE configuration | Not recorded | Selected explicitly and recorded |
| Precision | BF16 | BF16 |
| Location on server | `/root/venv` | `/root/venv-aitegin-2026.6.0b0` |

Full SDK 6 package list: `results/2026-12-10/environment_final_20261210T092538874102Z.txt`.

All experiments require the provided Furiosa NPU environment. Local machines
are used only for editing and Git.

---

## How to Run

Run every command from the repository root on the NPU server. Use a new
output file or directory for each run; the scripts refuse to overwrite results.

### 1. Verify the shared models

```bash
python models/verify_project_models.py --model smallcnn
python models/verify_project_models.py --model resnet18_chunked
```

### 2. Repeated benchmarks (SmallCNN, ResNet-18, attention) — SDK 4

```bash
python experiments/ai-baseline/repeat_benchmarks.py --output-dir run-results
python experiments/ai-baseline/repeat_benchmarks.py --models attention_core --output-dir attention-results
python experiments/ai-baseline/summarize_benchmarks.py attention-results
```

Single SmallCNN run: `python experiments/ai-baseline/benchmark_smallcnn_json.py --output smallcnn-results.json`.
The scripts exit with an error if any correctness check fails.

### 3. First-call benchmark (compiler cache disabled) — SDK 4

```bash
python -u experiments/ai-baseline/benchmark_first_call.py --mode eager   --output first-eager.json
python -u experiments/ai-baseline/benchmark_first_call.py --mode compile --output first-compile.json
```

Run each mode in a fresh process. The full 5-pair loop with alternating order is in
[results/2026-12-10/README.md](results/2026-12-10/README.md).

### 4. GPT-2 — SDK 4

```bash
python experiments/gpt2/download_gpt2_weights.py      # once, caches pinned weights
python -u experiments/gpt2/benchmark_gpt2_json.py --warmup 10 --runs 50 --repeats 3
```

Diagnostics and details: [experiments/gpt2/README.md](experiments/gpt2/README.md).

### 5. PE comparison, profiling and GPT-2 final study — SDK 6

```bash
source /root/venv-aitegin-2026.6.0b0/bin/activate

python -u experiments/profiling/benchmark_smallcnn_pe.py --pe 1 --trial 1   # repeat for --pe 1/2/4, --trial 1/2/3
python -u experiments/profiling/profile_smallcnn_simple.py --mode Eager --pe 1
python -u experiments/profiling/profile_gpt2_simple.py --mode Compile
python -u experiments/profiling/check_gpt2_latency_simple.py
```

Run jobs one at a time and avoid other NPU workloads. The GPT-2 final study runner
(`run_experiments.py`, `experiment_worker.py`, `finish_project.py`) and its options are
described in [experiments/profiling/README_SDK6_20261208.md](experiments/profiling/README_SDK6_20261208.md).

### 6. Profiling tools and dashboard

See [experiments/profiling/README.md](experiments/profiling/README.md).
The dashboard is rebuilt and published by `.github/workflows/dashboard.yml`.

### 7. Use the models in your own script

```python
from models.project_models import build_model_pair, make_input

reference, model = build_model_pair("smallcnn", seed=42)   # or "resnet18_chunked"
x = make_input("smallcnn", batch=1, seed=43)
```

See [models/README.md](models/README.md) for the full Eager/Compile example.

---

## Methodology

Every experiment follows the same order: **check correctness first, then measure speed.**

- **Correctness:** the CPU reference, NPU Eager and NPU Compile outputs are
  compared pairwise with `rtol=0.01`, `atol=0.01`. GPT-2 also uses top-1 token
  agreement, reference-logit gap and KL/TV diagnostics, because its raw logits
  do not pass this check.
- **CPU fallback disabled:** `config.cpu_fallback(False)`, so unsupported
  operations fail visibly instead of silently running on the CPU.
- **Timing:** 10 warm-up calls, then 50 timed calls per mode. Includes the model
  call and output transfer to CPU. Excludes input transfer, setup and first compilation.
- **Repetition:** SDK 4 benchmarks use 5 fresh processes; SDK 6 benchmarks use
  3 fresh processes per setting, with the mode order alternated. CV is the
  standard deviation of the run means divided by their mean. The SDK 4 GPT-2
  benchmark ran 3 rounds per input in one process.
- **Compiler cache:** the first-call benchmark disables the Furiosa artifact cache
  with `config.context(cache_dir=None)`. All other benchmarks reuse the persistent
  cache, so they are warm measurements, not cold starts.
- **PE configuration:** SDK 6 runs select the PE fusion before allocating the
  device and record the effective value. SDK 4 runs did not record it.
- **Traceability:** each JSON report records software versions, process ID,
  model source and input SHA-256 hashes, and (SDK 6) the PE fusion.
- **Limitations:** SmallCNN, ResNet-18 and attention use random weights and
  synthetic inputs, so matching outputs show numerical agreement, not
  classification accuracy. First-call and PE results cover SmallCNN only.
  Memory usage was not measured. Clock speed, temperature and other NPU users
  were not recorded automatically.

### ResNet-18 workaround

Convolutions with 512 output channels fail to compile. Following the mentor's
advice, `ChunkedConv2d` splits each one into four 128-channel convolutions and
concatenates the results. BatchNorm is fused into the convolutions first. Five
layers in ResNet-18 are replaced (`models/project_models.py`). Batch sizes above 1
still fail (`insufficient sequencer entries`), which the mentor confirmed is a known issue.

---

## Project Structure

```
262RCOSE45700/
├── models/                     # Shared models (SmallCNN, chunked ResNet-18) + verification
├── experiments/
│   ├── ai-baseline/            # Benchmark runner, repeated runs, first-call benchmark, summary tool
│   ├── compiler-issues/        # Conv2d / ResNet compiler error reproductions + workaround
│   ├── attention/              # Attention core and its NPU correctness tests
│   ├── gpt2/                   # GPT-2 workload, numerical checks and benchmark
│   └── profiling/              # Trace recording/analysis, dashboard builder, SDK 6 PE + GPT-2 final runners
├── results/<YYYY-MM-DD>/       # Logs, JSON and CSV, one folder per experiment date
└── .github/workflows/          # CI and dashboard deployment
```

---

## Roadmap

- [x] Run MLP and SmallCNN in Eager and Compile modes
- [x] Reproduce the ResNet-18 compiler error and apply the chunking workaround
- [x] Validate SmallCNN and chunked ResNet-18 with CPU fallback disabled
- [x] Benchmark runner with JSON output (#4, #5)
- [x] Repeated benchmarks for SmallCNN and ResNet-18 batch 1 (#8, #10, #12)
- [x] Attention core correctness and benchmark (#13, #17)
- [x] Profiling scripts and dashboard (#14, #15)
- [x] GPT-2 workload, numerical diagnostics and warm benchmark (#18)
- [x] Compare 1, 2 and 4 PE configurations (mentor suggestion, 11/20) — SmallCNN
- [x] First-run (compile) time with the compiler cache disabled (#20, #21) — SmallCNN batch 1
- [x] Run profiling on the NPU (launch counts recorded; busy/idle not computable, see above)
- [x] Resolve the GPT-2 Compile slowdown on SDK 6 (transformers 5.15.0)
- [x] GPT-2 final study in 3 fresh processes on SDK 6 (#19)
- [x] Document ResNet-18 batch > 1 as a limitation
- [ ] Agree GPT-2 numerical acceptance criteria with the mentor
- [ ] Ask the mentor about profiler timestamp alignment
- [ ] Final analysis and report (due 12/17)
- Out of scope this semester: memory usage, first-call and PE tests for other models

---

## Team

| Name | GitHub | Role |
|---|---|---|
| Nur Amirah Alya | @nuramirahalya | Project manager, profiling tools, dashboard, documentation |
| Aitegin Altynbekova | @aitegin019 | Models, compiler investigation, attention and GPT-2 workloads, SDK 6 PE and profiling experiments |
| Aitegin Kydyralieva | @aiteginkk | Benchmark runner, repeated benchmarks, attention benchmark, first-call benchmark |

Industry mentor: 김종욱 (FuriosaAI) · Professor: 황영숙

---

## Team Rules

### Repository

- **Main repository: https://github.com/nuramirahalya/262RCOSE45700**
- **Integration branch:** `develop`
- **Per-student repositories:** forks by @aitegin019 and @aiteginkk

### Branches

| Branch | Purpose |
|---|---|
| `main` | Stable, deliverable version |
| `develop` | Integration branch |
| `feature/<issue#>-<name>` | One feature or fix per Issue |
| `model/<name>` | ML experiment branches |

### Rules

- Do not push directly to `main` or `develop`. All changes go through a Pull Request.
- Every PR needs at least 1 review and passing CI checks before merging.
- One Issue per task, one purpose per PR.
- Commit messages describe what changed (no `update` or `final`).
- Every member commits under their own GitHub account.
- AI-generated code must be reviewed and understood by a team member before committing.
- Never commit `.venv/`, `__pycache__/`, `.env`, API keys or large raw result files.
- Each experiment PR includes the script, its log/CSV in `results/<date>/`, and a note on what was tested and its limits.
