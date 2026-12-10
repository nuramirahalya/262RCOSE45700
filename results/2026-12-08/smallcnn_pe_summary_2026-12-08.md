# SmallCNN PE experiment — 8 December 2026

Validated from nine uploaded JSON reports: three fresh Python processes for each of 1, 2 and 4 PEs. All nine reports have different process IDs. The source model hash, input hash and recorded software environment match across the reports.

## Aggregate results

Values are the mean ± sample standard deviation of the three process means, in milliseconds (n = 3 processes per cell). Each process mean contains 50 timed calls. Speedup is the ratio of the aggregate Eager mean to the aggregate Compile mean; it is not the average of individual speedup ratios.

| PEs | Eager mean ± between-process SD (ms) | Compile mean ± between-process SD (ms) | Compile speedup | Eager CV between process means | Compile CV between process means |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.311504 ± 0.008661 | 1.025045 ± 0.002821 | 1.2795× | 0.660% | 0.275% |
| 2 | 0.994074 ± 0.012115 | 0.767396 ± 0.001232 | 1.2954× | 1.219% | 0.161% |
| 4 | 0.959457 ± 0.118690 | 0.538938 ± 0.003617 | 1.7803× | 12.371% | 0.671% |

## Individual process results

| PEs | Trial | PID | Mode order | Eager mean (ms) | Compile mean (ms) | Speedup |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 1 | 89384 | Eager then Compile | 1.319028 | 1.027001 | 1.2843× |
| 1 | 2 | 94811 | Compile then Eager | 1.302037 | 1.026323 | 1.2686× |
| 1 | 3 | 95500 | Eager then Compile | 1.313446 | 1.021812 | 1.2854× |
| 2 | 1 | 90111 | Eager then Compile | 1.001998 | 0.765989 | 1.3081× |
| 2 | 2 | 93672 | Compile then Eager | 0.980128 | 0.768282 | 1.2757× |
| 2 | 3 | 95568 | Eager then Compile | 1.000095 | 0.767917 | 1.3023× |
| 4 | 1 | 91345 | Eager then Compile | 0.897955 | 0.535068 | 1.6782× |
| 4 | 2 | 92542 | Compile then Eager | 0.884141 | 0.539515 | 1.6388× |
| 4 | 3 | 95636 | Eager then Compile | 1.096276 | 0.542232 | 2.0218× |

## Verification and protocol

- All nine reports passed. All 72 saved numerical comparisons report finite outputs, allclose=true and maximum absolute difference 0.0. Intermediate timed outputs were not individually checked.
- All 900 individual timings are present, finite and positive: 9 processes × 2 modes × 50 calls. Each mode has 150 timings per PE setting.
- Recomputed per-process counts, means, medians, sample standard deviations, minima, maxima and speedup ratios match the stored values.
- Workload: existing SmallCNN, random BF16 weights, model seed 42; synthetic BF16 input [1, 3, 64, 64], input seed 43.
- CPU reference uses BF16. CPU fallback disabled; strict default Furiosa backend; Compile uses mode=default, fullgraph=true, dynamic=false.
- Ten warm-up calls per mode; profiler disabled. Timing includes forward execution and complete BF16 output copy to CPU. Input transfer, setup, initial compilation and validation are outside timing.
- PE configuration was explicitly selected before device allocation and the effective Fusion was recorded. Each process uses one PE setting.
- Trials 1 and 3 run Eager before Compile; trial 2 reverses the order. Persistent compiler cache was reused; cache hits/misses were not verified. These are warm measurements, not controlled cold starts.
- Recorded environment: Python 3.12.3, PyTorch 2.14.1+cu130, furiosa-torch 2026.6.0b0, torchvision 0.29.2; CPU threads=30.

## Interpretation and limitations

- Compile is faster than Eager in every process. Four PEs have the lowest average latency among the tested settings for both modes.
- Compile latency decreases by 47.42% from 1 PE to 4 PEs (1.902× faster). This is workload-specific and does not establish linear PE scaling.
- Four-PE Eager trial 3 is slower: 1.096276 ms versus 0.897955 and 0.884141 ms in trials 1 and 2. Its median is also higher (1.075275 ms versus 0.875555 and 0.863316 ms), so the shift is not explained by one extreme sample alone. The cause is unknown. All three trials are retained.
- Between-process variation in Compile means is below 0.7% CV for each PE setting; the four-PE Eager means have 12.37% CV. The four-PE speedup varies from 1.639× to 2.022× across processes, so do not report only the largest ratio.
- There are only three process repeats per PE, using one input and one model configuration. Random inputs and weights do not establish classification accuracy. Concurrent NPU use, clocks and temperature were not automatically recorded.
- The separate SmallCNN profiler traces have missing device events and suspect host/device timestamp alignment. Do not calculate NPU utilization/idle percentages by overlapping those device events with host windows. The unprofiled timings above do not depend on those trace timestamps.
- GPT-2 repeatability on three fresh processes remains a separate task. The unexpected GPT-2 slowdown in the new SDK/PyTorch environment and profiler timestamp issue still need investigation; these SmallCNN results do not resolve them.

## Source identifiers

- Model source SHA-256: `813ed5d685cefc90a96ca4e64974280245ce2e8f6a815850e81a31b2cb6b7218`
- Input float32-byte SHA-256: `8e2fc0eb0d7ca63714274eecd790a930f149ff5bbe923800f874e8eb98c327e7`
- Per-file SHA-256 values, full source filenames and individual trial statistics are in smallcnn_pe_trials_2026-12-08.csv.

## Suggested wording for the report

Using Furiosa Torch 2026.6.0b0, we compared SmallCNN at 1, 2 and 4 PEs with three fresh-process trials per setting. All saved numerical checks passed with CPU fallback disabled. Mean Eager/Compile latencies were 1.312/1.025 ms, 0.994/0.767 ms and 0.959/0.539 ms, respectively, corresponding to Compile speedups of 1.28×, 1.30× and 1.78×. The four-PE Eager condition showed increased between-process variation, which is retained and reported. Measurements include output transfer to CPU and exclude input transfer, compilation and warm-up.
