"""Benchmark one SmallCNN PE setting in one fresh Python process.

Uses the existing model, fixed seeds and input shape. No profiler is active.
Run separately for each PE setting and trial. AI assistance: ChatGPT helped
draft this script.
"""

import argparse
import hashlib
import json
import os
import sys
import platform
import statistics
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ["FURIOSA_TORCH_PROFILE"] = "error"
WARMUP = 10
RUNS = 50


def compare(reference, actual, torch):
    reference, actual = reference.float(), actual.float()
    if reference.shape != actual.shape:
        raise ValueError("Reference and output shapes differ.")
    finite = bool(torch.isfinite(reference).all() and torch.isfinite(actual).all())
    return {
        "finite": finite,
        "outputs_close": finite and bool(torch.allclose(actual, reference, rtol=0.01, atol=0.01)),
        "max_abs_diff": (actual - reference).abs().max().item() if finite else None,
    }


def summarize(values):
    return {
        "count": len(values), "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values), "sample_stdev_ms": statistics.stdev(values),
        "min_ms": min(values), "max_ms": max(values),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pe", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--trial", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("smallcnn_pe_2026.6.0b0"))
    args = parser.parse_args()
    if version("furiosa-torch") != "2026.6.0b0":
        raise RuntimeError("Activate the Furiosa Torch 2026.6.0b0 environment.")

    import torch
    import torch.furiosa
    from torch.furiosa import config

    # PE-level configuration must precede allocations and fusion queries.
    torch.furiosa.set_fusion(args.pe)
    fusion = torch.furiosa.get_fusion()
    if fusion.num_fusion != args.pe:
        raise RuntimeError(f"Requested {args.pe} PEs, got {fusion}")
    print("Effective fusion:", fusion, flush=True)

    # Support this repository's models/ directory and the original flat
    # /root/furiosa-project working directory used for the recorded runs.
    model_dir = Path(__file__).resolve().parents[2] / "models"
    if (model_dir / "project_models.py").is_file():
        sys.path.insert(0, str(model_dir))
    import project_models

    source = Path(project_models.__file__).resolve()
    reference, model = project_models.build_model_pair("smallcnn", seed=42)
    reference, model = reference.eval(), model.eval()
    if not all(p.dtype == torch.bfloat16 for p in model.parameters()):
        raise TypeError("The existing candidate model must have BF16 parameters.")
    x_cpu = project_models.make_input("smallcnn", batch=1, seed=43)
    if tuple(x_cpu.shape) != (1, 3, 64, 64) or x_cpu.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 SmallCNN input [1, 3, 64, 64].")

    order = ["Eager", "Compile"] if args.trial % 2 else ["Compile", "Eager"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result_path = args.output_dir / f"smallcnn_pe{args.pe}_trial{args.trial}_{stamp}.json"
    report = {
        "status": "running", "started_utc": stamp, "process_id": os.getpid(),
        "trial": args.trial, "model": "smallcnn", "model_seed": 42, "input_seed": 43,
        "input_shape": list(x_cpu.shape), "dtype": "bfloat16", "device": "furiosa:0",
        "cpu_reference_dtype": str(next(reference.parameters()).dtype),
        "input_float32_sha256": hashlib.sha256(x_cpu.float().contiguous().numpy().tobytes()).hexdigest(),
        "model_source": str(source), "model_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "pe_fusion": fusion.num_fusion, "fusion": repr(fusion),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "furiosa_torch": version("furiosa-torch"),
                        "torchvision": version("torchvision"), "cpu_threads": torch.get_num_threads()},
        "cpu_fallback": False, "profiler_active": False, "NPU_profile_setting": "error",
        "compile_mode": "default", "compile_fullgraph": True, "compile_dynamic": False,
        "rtol": 0.01, "atol": 0.01, "mode_order": order,
        "warmup_calls_per_mode": WARMUP, "timed_calls_per_mode": RUNS,
        "timing_scope": "Forward plus complete BF16 output copy to CPU; inputs already on NPU",
        "excluded_from_timing": "Model setup, CPU reference, H2D, initial calls/compilation, correctness checks, warm-up",
        "cache_policy": "Existing SDK persistent compiler cache reused across processes; cache hits/misses not verified; no cold-start claim",
        "output_checks": "Initial and final timed outputs checked; intermediate timed outputs are not individually checked",
        "limitations": "Random weights and synthetic input; numerical agreement does not establish classification accuracy. Concurrent NPU use is not automatically detected.",
        "checks": {}, "results": {},
    }

    try:
        with torch.inference_mode(), config.cpu_fallback(False):
            expected = reference(x_cpu).detach().cpu()
            model = model.to("furiosa:0")
            x = x_cpu.to("furiosa:0")
            compiled = torch.compile(model, backend=torch.furiosa.backend,
                                     mode="default", fullgraph=True, dynamic=False)
            functions = {"Eager": model, "Compile": compiled}
            initial = {}
            for mode in order:
                print(f"Checking {mode} outside timing...", flush=True)
                initial[mode] = functions[mode](x).detach().cpu()
                if initial[mode].dtype != torch.bfloat16:
                    raise TypeError("Expected BF16 NPU output.")
                report["checks"][f"CPU_vs_{mode}"] = compare(expected, initial[mode], torch)
            report["checks"]["Eager_vs_Compile"] = compare(initial["Eager"], initial["Compile"], torch)
            print(json.dumps(report["checks"], indent=2), flush=True)
            if not all(row["outputs_close"] for row in report["checks"].values()):
                raise ValueError("Initial correctness check failed; timings skipped.")

            final = {}
            for mode in order:
                run = functions[mode]
                print(f"{mode}: {WARMUP} warm-ups, then {RUNS} timed calls...", flush=True)
                for _ in range(WARMUP):
                    run(x).detach().cpu()
                samples = []
                for _ in range(RUNS):
                    start = time.perf_counter_ns()
                    output = run(x).detach().cpu()
                    samples.append((time.perf_counter_ns() - start) / 1_000_000)
                final[mode] = output
                summary = summarize(samples)
                check = compare(expected, output, torch)
                report["results"][mode] = {
                    "samples_ms": samples, "summary": summary,
                    "final_vs_CPU": check,
                    "final_vs_initial": compare(initial[mode], output, torch),
                }
                if output.dtype != torch.bfloat16 or not check["outputs_close"]:
                    raise ValueError(f"{mode} final output failed the CPU comparison.")
                if not report["results"][mode]["final_vs_initial"]["outputs_close"]:
                    raise ValueError(f"{mode} final output differs from its initial output.")
                print(f"{mode} mean: {summary['mean_ms']:.6f} ms", flush=True)

            report["checks"]["final_Eager_vs_Compile"] = compare(final["Eager"], final["Compile"], torch)
            if not report["checks"]["final_Eager_vs_Compile"]["outputs_close"]:
                raise ValueError("Final Eager/Compile comparison failed.")
        report["compile_speedup"] = (
            report["results"]["Eager"]["summary"]["mean_ms"] /
            report["results"]["Compile"]["summary"]["mean_ms"]
        )
        report["status"] = "passed"
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        with result_path.open("x") as handle:
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        print("Saved:", result_path.resolve(), flush=True)

    print(f"SUCCESS: PE={args.pe}, trial={args.trial}, Compile speedup={report['compile_speedup']:.3f}x", flush=True)


if __name__ == "__main__":
    main()
