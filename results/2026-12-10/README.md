# SmallCNN first-call benchmark

SmallCNN batch 1 on Furiosa RNGD, with BF16 inputs and CPU fallback disabled. Each trial ran Eager and Compile in separate fresh Python processes. The mode order alternated across five pairs. Furiosa's compiled-artifact cache was disabled using `config.context(cache_dir=None)`.

| Metric | Eager | Compile |
|---|---:|---:|
| Median time through first output | 2,768.232 ms | 729.795 ms |
| Median of the five warm run means | 0.901 ms | 0.428 ms |

Compile reached break-even on request 1 in all five pairs. All ten runs passed the CPU-reference comparison with rtol=0.01 and atol=0.01.

Timing starts after model and input placement on the NPU and includes copying the output back to the CPU. Time through first output adds the `torch.compile(...)` setup call to the first inference call for Compile. The first compiled call can include compilation and execution. Warm measurements use 10 warm-up calls and 50 timed calls per process.

The break-even estimate uses first-output time plus the run's warm mean for each subsequent request. These results characterize SmallCNN batch 1 under this cache setting.

## Reproduce

From the repository root on the Furiosa server, run this Bash block with the Furiosa Python environment active:

    (
      set -e -o pipefail
      run_dir=$(mktemp -d first-call-repeated-XXXXXX)
      for trial in 1 2 3 4 5; do
        if (( trial % 2 == 1 )); then
          modes=(eager compile)
        else
          modes=(compile eager)
        fi
        for mode in "${modes[@]}"; do
          run_path="$run_dir/trial-${trial}-${mode}"
          python -u experiments/ai-baseline/benchmark_first_call.py \
            --mode "$mode" --output "${run_path}.json" 2>&1 |
            tee "${run_path}.log"
        done
      done
      printf 'Results directory: %s\n' "$run_dir"
    )

The [summary](first-call-repeated-kz5UJI/summary.json), per-trial reports, and logs are in `first-call-repeated-kz5UJI/`.
