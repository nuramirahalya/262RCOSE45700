"""Capture SmallCNN traces using the existing project model and Furiosa SDK 6.

Run one mode per process. Check five inputs against the CPU reference, warm
up outside the trace, then record three forwards and a separate H2D example.
AI assistance: ChatGPT helped draft this script.
"""

import argparse
import hashlib
import json
import os
import sys
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

# Select device-task tracing before importing Torch.
os.environ["FURIOSA_TORCH_PROFILE"] = "info"


def compare(reference, actual, torch):
    reference, actual = reference.float(), actual.float()
    if reference.shape != actual.shape:
        raise ValueError("Reference and NPU output shapes differ.")
    finite = bool(torch.isfinite(reference).all() and torch.isfinite(actual).all())
    if not finite:
        raise FloatingPointError("Reference or NPU output contains NaN/infinity.")
    return {
        "finite": finite,
        "outputs_close": bool(torch.allclose(actual, reference, rtol=0.01, atol=0.01)),
        "max_abs_diff": (actual - reference).abs().max().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("Eager", "Compile"), required=True)
    parser.add_argument("--pe", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("profiles_2026.6.0b0"))
    args = parser.parse_args()
    if version("furiosa-torch") != "2026.6.0b0":
        raise RuntimeError("Activate the Furiosa Torch 2026.6.0b0 environment.")

    import torch
    import torch.furiosa
    from torch.furiosa import config, profiler

    # Configure PEs before allocations or get_fusion(). The SDK may emit its
    # documented warning that PE-level fusion is an advanced configuration.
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

    reference, model = project_models.build_model_pair("smallcnn", seed=42)
    reference, model = reference.eval(), model.eval()
    if not all(p.dtype == torch.bfloat16 for p in model.parameters()):
        raise TypeError("The existing candidate model must have BF16 parameters.")
    reference_dtype = str(next(reference.parameters()).dtype)
    model_source = Path(project_models.__file__).resolve()
    checks = []

    with torch.inference_mode(), config.cpu_fallback(False):
        model = model.to("furiosa:0")
        run = model if args.mode == "Eager" else torch.compile(
            model, backend=torch.furiosa.backend, mode="default", fullgraph=True, dynamic=False
        )

        for seed in range(43, 48):
            x_cpu = project_models.make_input("smallcnn", batch=1, seed=seed)
            if tuple(x_cpu.shape) != (1, 3, 64, 64) or x_cpu.dtype != torch.bfloat16:
                raise ValueError("Expected BF16 SmallCNN input [1, 3, 64, 64].")
            expected = reference(x_cpu).detach().cpu()
            x_npu = x_cpu.to("furiosa:0")
            print(f"Checking {args.mode}, input seed {seed}...", flush=True)
            actual = run(x_npu).detach().cpu()
            if actual.dtype != torch.bfloat16:
                raise TypeError("Expected BF16 NPU output.")
            check = {"input_seed": seed, **compare(expected, actual, torch)}
            checks.append(check)
            print(json.dumps(check), flush=True)
            if not check["outputs_close"]:
                raise ValueError("CPU comparison failed; profiling has been stopped.")
            if seed == 43:
                first_cpu, first_npu, first_expected = x_cpu, x_npu, expected

        print("Warming up: 10 calls outside the trace...", flush=True)
        for _ in range(10):
            run(first_npu).detach().cpu()

        args.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        trace = args.output_dir / f"smallcnn_{args.mode.lower()}_pe{args.pe}_{stamp}.json"
        metadata = trace.with_suffix(".metadata.json")
        if trace.exists() or metadata.exists():
            raise FileExistsError("A result with this timestamp already exists.")

        profiled_outputs = []
        print("Recording three warm iterations and one separate H2D diagnostic...", flush=True)
        with profiler.Profiler(str(trace)):
            for index in range(3):
                with profiler.RecordFunction(f"warm-forward-plus-output/{index}"):
                    with profiler.RecordFunction("model-forward"):
                        output = run(first_npu)
                    with profiler.RecordFunction("output-copy"):
                        profiled_outputs.append(output.detach().cpu())
            with profiler.RecordFunction("separate-end-to-end-diagnostic"):
                with profiler.RecordFunction("input-copy"):
                    copied = first_cpu.to("furiosa:0")
                with profiler.RecordFunction("e2e-model-forward"):
                    output = run(copied)
                with profiler.RecordFunction("e2e-output-copy"):
                    e2e_cpu = output.detach().cpu()

        profile_checks = [compare(first_expected, output, torch) for output in profiled_outputs]
        e2e_check = compare(first_expected, e2e_cpu, torch)

    passed = all(row["outputs_close"] for row in profile_checks + [e2e_check])
    report = {
        "status": "profile_captured" if passed else "profile_output_check_failed",
        "mode": args.mode, "trace": str(trace.resolve()), "model": "smallcnn",
        "model_source": str(model_source),
        "model_source_sha256": hashlib.sha256(model_source.read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "furiosa_torch": version("furiosa-torch"),
                        "torchvision": version("torchvision"), "cpu_threads": torch.get_num_threads()},
        "device": "furiosa:0", "dtype": "bfloat16", "cpu_reference_dtype": reference_dtype,
        "pe_fusion": fusion.num_fusion, "fusion": repr(fusion),
        "model_seed": 42, "checked_input_seeds": list(range(43, 48)),
        "profile_input_seed": 43, "input_shape": list(first_cpu.shape),
        "profile_input_float32_sha256": hashlib.sha256(first_cpu.float().contiguous().numpy().tobytes()).hexdigest(),
        "cpu_fallback": False, "compile_fullgraph": args.mode == "Compile",
        "compile_dynamic": False if args.mode == "Compile" else None,
        "rtol": 0.01, "atol": 0.01, "warmup_calls": 10, "profiled_warm_iterations": 3,
        "NPU_profile_detail": "info", "checks": checks,
        "profile_output_checks": profile_checks, "end_to_end_output_check": e2e_check,
        "profile_scope": "Warm forward plus output copy; H2D only in a separate labelled diagnostic",
        "cache_policy": "Existing persistent SDK cache reused; cache hits/misses not verified; initial calls and compilation outside trace",
        "limitations": "Profiler overhead affects wall times. Output-copy spans include waiting for NPU computation. Use unprofiled runs for benchmark latency. Random weights and synthetic inputs do not establish classification accuracy.",
    }
    with metadata.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("TRACE:", trace.resolve(), flush=True)
    print("METADATA:", metadata.resolve(), flush=True)
    if not passed:
        raise SystemExit("A profiled output failed the CPU comparison; inspect metadata.")
    print("SUCCESS: profile captured; all checked outputs match the CPU reference within tolerance.", flush=True)


if __name__ == "__main__":
    main()
