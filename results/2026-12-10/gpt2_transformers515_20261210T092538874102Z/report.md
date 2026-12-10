# GPT-2 final warm timing study

Three fresh processes per mode; five fixed inputs per process; 10 untimed warm-ups and 50 timed calls per input. All jobs run sequentially at verified PE fusion 1 with profiling disabled.

Timing includes the model forward and complete BF16 output copy to CPU. Setup, input transfer, initial calls, compilation, numerical checks and warm-up are excluded. Persistent compiler caches are reused. These are warm measurements, not controlled cold starts.

Numerical acceptance is not assigned. Finite full-logit allclose failures are preserved in worker JSON reports. The observed timings do not establish numerical equivalence or task accuracy. Only the initial and final timed outputs are numerically checked.

| Input | Eager mean ± between-process SD (ms) | Compile mean ± between-process SD (ms) | Eager/Compile timing ratio |
|---|---:|---:|---:|
| campus | 138.200773 ± 0.165794 | 4.214851 ± 0.027496 | 32.7890× |
| cooking | 138.256619 ± 0.048865 | 4.238869 ± 0.026547 | 32.6164× |
| original_diagnostic | 138.384252 ± 0.120053 | 4.283421 ± 0.023334 | 32.3069× |
| science | 138.229872 ± 0.069247 | 4.252295 ± 0.018630 | 32.5071× |
| travel | 138.201669 ± 0.094877 | 4.258839 ± 0.040408 | 32.4506× |

Each cell contains 150 timings from three fresh processes. The SD is the sample standard deviation of the three process means. Timing ratios are ratios of aggregate means. The three trial means and all raw samples are retained.

Recorded software versions, model revision, source/input hashes, process IDs, effective PE configuration, numerical diagnostics and within-mode output stability checks are in the worker JSON files.
