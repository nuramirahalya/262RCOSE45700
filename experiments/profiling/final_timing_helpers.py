"""Timing helpers reused from the existing GPT-2 benchmark."""
import math
import statistics
import time

def summarize_ms(samples):
    """Descriptive timing statistics; no independence or confidence claim."""
    values = sorted(float(x) for x in samples)
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Timings must be a nonempty list of finite positive values.")
    rank = 0.95 * (len(values) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    p95 = values[lower] + (rank - lower) * (values[upper] - values[lower])
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p95_ms": p95,
        "sample_stddev_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min_ms": values[0],
        "max_ms": values[-1],
    }

def measure_warm(model_fn, inputs, *, warmup, runs, clock=time.perf_counter_ns):
    """Caller supplies inference mode. Copies complete outputs to CPU per call."""
    if warmup < 1 or runs < 1:
        raise ValueError("Warm-up and timed iteration counts must be positive.")
    output = None
    for _ in range(warmup):
        output = model_fn(**inputs).detach().cpu()
    samples = []
    for _ in range(runs):
        start = clock()
        output = model_fn(**inputs).detach().cpu()
        elapsed_ms = (clock() - start) / 1_000_000
        if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
            raise RuntimeError("The clock produced an invalid elapsed time.")
        samples.append(elapsed_ms)
    return samples, output
