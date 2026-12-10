"""One model, one mode and one fusion setting per fresh Python process.

Targets the confirmed furiosa-torch 2026.6.0b0 environment. Existing models,
inputs, numerical diagnostics and timing helpers are reused without editing.
"""

import argparse
import copy
import hashlib
import importlib
import json
import os
import platform
import re
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def optional_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def find_file(root, name):
    for directory in (root, root / "experiments/gpt2", root / "models"):
        path = directory / name
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f"Cannot find {name} under {root} or its model directories.")


def fusion_metadata(value):
    result = {"representation": repr(value)}
    for field in ("num_fusion", "num_pe_per_cluster", "num_chips", "num_clusters_per_chip"):
        raw = getattr(value, field, None)
        if isinstance(raw, int) and not isinstance(raw, bool):
            result[field] = raw
        else:
            match = re.search(r"\b" + field + r"=(\d+)\b", repr(value))
            if match:
                result[field] = int(match.group(1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model", choices=("gpt2", "smallcnn"), required=True)
    parser.add_argument("--mode", choices=("Eager", "Compile"), required=True)
    parser.add_argument("--pe", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--phase", choices=("benchmark", "profile"), required=True)
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--profile-iterations", type=int, default=3)
    parser.add_argument("--profile-detail", choices=("info", "trace"), default="info")
    args = parser.parse_args()
    if min(args.warmup, args.runs, args.profile_iterations, args.trial) < 1:
        parser.error("Iteration and trial counts must be positive.")
    root = args.project_root.resolve()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    if version("furiosa-torch") != "2026.6.0b0":
        raise RuntimeError("This bundle targets the confirmed 2026.6.0b0 SDK. Recheck APIs before using another release.")
    if args.model == "gpt2" and version("transformers") != "5.15.0":
        raise RuntimeError("Activate venv-aitegin-transformers-5.15.0 for this final study.")
    if args.phase == "profile":
        os.environ["FURIOSA_TORCH_PROFILE"] = args.profile_detail
    else:
        os.environ["FURIOSA_TORCH_PROFILE"] = "error"

    # Set search paths explicitly, so this also works from a team Git checkout.
    source_names = ["gpt2_token_gap_diagnostic.py"]
    source_names += (["gpt2_workload.py", "gpt2_fixed_inputs_seq64.json"]
                     if args.model == "gpt2" else ["project_models.py"])
    sources = {name: find_file(root, name) for name in source_names}
    sources["experiment_worker_sdk6.py"] = Path(__file__).resolve()
    sources["final_timing_helpers.py"] = Path(__file__).with_name("final_timing_helpers.py").resolve()
    for directory in {root, *(p.parent for p in sources.values())}:
        sys.path.insert(0, str(directory))
    import numpy as np
    import torch
    import torch.furiosa as ft
    from torch.furiosa import config
    from final_timing_helpers import measure_warm, summarize_ms
    from gpt2_token_gap_diagnostic import load_samples, token_metrics

    # Configure fusion before any NPU allocation or device query in this worker.
    ft.set_fusion(args.pe)
    fusion = fusion_metadata(ft.get_fusion())
    if fusion.get("num_fusion") != args.pe:
        raise RuntimeError(f"Requested PE fusion {args.pe}, but could not verify it: {fusion}")

    def now():
        return datetime.now(timezone.utc).isoformat()

    report = {
        "status": "running", "created_utc": now(), "pid": os.getpid(),
        "phase": args.phase, "model": args.model, "mode": args.mode, "trial": args.trial,
        "NPU_profile_setting": os.environ["FURIOSA_TORCH_PROFILE"],
        "device": "furiosa:0", "requested_pe_fusion": args.pe,
        "effective_fusion": fusion, "fusion_verified": True,
        "dtype": "bfloat16", "batch_size": 1, "cpu_fallback": False,
        "compile": {"mode": "default", "fullgraph": True, "dynamic": False},
        "numerical_acceptance": "not_assigned" if args.model == "gpt2" else "per_input_allclose",
        "cache_policy": {
            "policy": "Existing SDK persistent compiler cache preserved and shared across processes",
            "cache_cleared": False, "cache_hit_miss": "not_verified",
            "XDG_CACHE_HOME": os.environ.get("XDG_CACHE_HOME"),
            "first_calls": "Recorded separately; may include cached artifact loading or compilation; not controlled cold starts",
        },
        "measurement": {
            "scope": "Host wall time for model forward plus complete BF16 output copy to CPU",
            "input_transfer_included": False, "initial_calls_included": False,
            "warmup": args.warmup, "timed_calls_per_input": args.runs,
            "profiler_active_during_benchmark": False,
            "output_checks": "Initial output and final timed output; other timed outputs are not individually checked",
        },
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "torch": torch.__version__, "furiosa_torch": version("furiosa-torch"),
                        "transformers": version("transformers"), "torchvision": optional_version("torchvision"),
                        "cpu_threads": torch.get_num_threads(),
                        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None},
        "sources_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
        "cases": [],
    }
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")

    def save():
        report["updated_utc"] = now()
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def array(value):
        return value.detach().cpu().float().numpy()

    def digest(value):
        return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

    def signature(inputs):
        return {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in inputs.items()}

    def image_metrics(reference, actual):
        if reference.shape != actual.shape:
            raise ValueError("SmallCNN output shape differs from the CPU reference.")
        if not (np.isfinite(reference).all() and np.isfinite(actual).all()):
            raise FloatingPointError("Nonfinite SmallCNN outputs.")
        difference = np.abs(actual - reference)
        return {"finite": True,
                "raw_outputs_close": bool(np.allclose(actual, reference, rtol=0.01, atol=0.01)),
                "raw_max_abs_diff": float(difference.max()), "raw_mean_abs_diff": float(difference.mean())}

    try:
        print(f"{args.phase}: {args.model}, {args.mode}, fusion={fusion}, trial={args.trial}", flush=True)
        if args.model == "gpt2":
            workload = importlib.import_module("gpt2_workload")
            samples = load_samples(sources["gpt2_fixed_inputs_seq64.json"], workload.MODEL_ID, workload.MODEL_REVISION)
            cases = [{"name": str(sample.get("name", sample.get("id", f"input_{i + 1}"))),
                      "cpu_inputs": workload.make_gpt2_inputs(sample),
                      "input_ids_sha256": sample["input_ids_sha256"]}
                     for i, sample in enumerate(samples)]
            if args.phase == "profile":
                cases = cases[:1]  # identical fixed passage for Eager and Compile
            reference, candidate = workload.build_gpt2_pair()
            reference_bf16 = copy.deepcopy(candidate).eval()
            report.update({"model_id": workload.MODEL_ID, "revision": workload.MODEL_REVISION,
                           "sequence_length": 64, "use_cache": False})
        else:
            workload = importlib.import_module("project_models")
            reference, candidate = workload.build_model_pair("smallcnn", seed=42)
            x = workload.make_input("smallcnn", batch=1, seed=43)
            cases = [{"name": "smallcnn_seed43_batch1", "cpu_inputs": {"x": x},
                      "input_float32_sha256": digest(array(x))}]
            reference_bf16 = None
            report.update({"model_seed": 42, "input_seed": 43})
        reference = reference.eval()
        candidate = candidate.eval()
        report["parameter_count"] = sum(p.numel() for p in candidate.parameters())
        report["reference_parameter_dtype"] = str(next(reference.parameters()).dtype)
        save()

        with config.cpu_fallback(False), torch.inference_mode():
            candidate = candidate.to("furiosa:0")
            run = candidate if args.mode == "Eager" else torch.compile(
                candidate, backend=ft.backend, mode="default", fullgraph=True, dynamic=False)
            for case in cases:
                cpu_inputs = case["cpu_inputs"]
                row = {key: value for key, value in case.items() if key != "cpu_inputs"}
                row.update({"input_signature": signature(cpu_inputs), "status": "running"})
                report["cases"].append(row)
                save()
                expected = array(reference(**cpu_inputs))
                bf16 = array(reference_bf16(**cpu_inputs)) if reference_bf16 is not None else None
                inputs = {key: value.to("furiosa:0") for key, value in cpu_inputs.items()}
                print(f"Initial {args.mode} call for {case['name']} (excluded from warm timing)...", flush=True)
                started = time.perf_counter_ns()
                initial_cpu = run(**inputs).detach().cpu()
                row["first_call_ms_exploratory"] = (time.perf_counter_ns() - started) / 1_000_000
                if initial_cpu.dtype != torch.bfloat16:
                    raise TypeError("Expected BF16 output; the transfer timing scope would otherwise differ.")
                initial = array(initial_cpu)
                row["initial_output_float32_sha256"] = digest(initial)
                if args.model == "gpt2":
                    row["diagnostics"] = {
                        "vs_CPU_FP32": token_metrics(expected, initial),
                        "vs_CPU_BF16": token_metrics(bf16, initial, reference_is_bf16=True),
                        "CPU_BF16_vs_CPU_FP32": token_metrics(expected, bf16),
                    }
                    print(f"CPU BF16 raw allclose: {row['diagnostics']['vs_CPU_BF16']['raw_outputs_close']} (recorded separately)", flush=True)
                else:
                    row["diagnostics"] = {"vs_CPU_reference": image_metrics(expected, initial)}
                    if not row["diagnostics"]["vs_CPU_reference"]["raw_outputs_close"]:
                        raise ValueError("SmallCNN correctness check failed; this configuration will not be benchmarked.")
                save()

                if args.phase == "benchmark":
                    print(f"Warm-up {args.warmup}, then {args.runs} timed calls...", flush=True)
                    values, last = measure_warm(run, inputs, warmup=args.warmup, runs=args.runs)
                    last = array(last)
                    if args.model == "gpt2":
                        checked = token_metrics(bf16, last, reference_is_bf16=True)
                    else:
                        checked = image_metrics(expected, last)
                        if not checked["raw_outputs_close"]:
                            raise ValueError("SmallCNN final output failed correctness.")
                    row.update({"samples_ms": values, "summary": summarize_ms(values),
                                "last_output_diagnostics": {key: value for key, value in checked.items() if key != "per_position"},
                                "last_output_exact_match_to_initial": bool(np.array_equal(last, initial))})
                    print(f"{case['name']}: mean {row['summary']['mean_ms']:.3f} ms", flush=True)
                else:
                    for _ in range(args.warmup):
                        run(**inputs).detach().cpu()
                    trace_path = args.output.with_suffix(".trace.json")
                    if trace_path.exists():
                        raise FileExistsError(f"Refusing to overwrite {trace_path}")
                    from torch.furiosa.profiler import Profiler, RecordFunction
                    with Profiler(str(trace_path)):
                        for i in range(args.profile_iterations):
                            with RecordFunction(f"swp/measured_iteration/{i:03d}"):
                                with RecordFunction("swp/model-forward"):
                                    output = run(**inputs)
                                with RecordFunction("swp/output-copy"):
                                    final_cpu = output.detach().cpu()
                        # Separate diagnostic: includes H2D; not included in the measured-iteration summary.
                        with RecordFunction("swp/diagnostic_end_to_end"):
                            with RecordFunction("swp/input-copy"):
                                copied = {key: value.to("furiosa:0") for key, value in cpu_inputs.items()}
                            with RecordFunction("swp/e2e-model-forward"):
                                e2e_output = run(**copied)
                            with RecordFunction("swp/e2e-output-copy"):
                                e2e_cpu = e2e_output.detach().cpu()
                    # Check after the profiler exits, keeping diagnostic CPU work out of the trace.
                    final = array(final_cpu)
                    if not (np.isfinite(final).all() and np.isfinite(array(e2e_cpu)).all()):
                        raise FloatingPointError("Nonfinite profiled output.")
                    checked = (token_metrics(bf16, final, reference_is_bf16=True) if args.model == "gpt2"
                               else image_metrics(expected, final))
                    if args.model == "smallcnn" and not checked["raw_outputs_close"]:
                        raise ValueError("SmallCNN profiled output failed correctness.")
                    row.update({"trace_path": str(trace_path.resolve()),
                                "profile_iterations": args.profile_iterations,
                                "profile_output_exact_match_to_initial": bool(np.array_equal(final, initial)),
                                "profile_final_output_diagnostics": {key: value for key, value in checked.items() if key != "per_position"},
                                "profile_detail": args.profile_detail})
                    from analyze_traces import analyze
                    trace_summary = analyze(trace_path)
                    summary_path = args.output.with_suffix(".trace_summary.json")
                    with summary_path.open("x") as handle:
                        json.dump(trace_summary, handle, indent=2, allow_nan=False)
                        handle.write("\n")
                    row["trace_summary_path"] = str(summary_path.resolve())
                    row["device_timeline_status"] = trace_summary["device_timeline_status"]
                    row["trace_iteration_windows"] = trace_summary["iteration_windows"]
                    print(f"Device timeline: {row['device_timeline_status']}; iterations: {trace_summary['iteration_windows']}", flush=True)
                row["status"] = "completed"
                save()
        report["status"] = "completed"
        save()
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "execution_failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    print(f"RESULT: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
