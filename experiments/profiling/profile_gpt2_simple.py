"""Profile the existing GPT-2 workload with Furiosa Torch 2026.6.0b0.

One mode per invocation. Five fixed inputs are checked first; the first input
is then profiled. This records traces and numerical diagnostics, not latency
benchmark results. AI assistance: ChatGPT helped draft this script.
"""

import argparse
import copy
import json
import os
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

# Set NPU trace detail before importing Torch or starting a profiler.
os.environ["FURIOSA_TORCH_PROFILE"] = "info"


def compare(reference, actual, torch):
    reference, actual = reference.float(), actual.float()
    if reference.shape != actual.shape:
        raise ValueError("Reference and NPU output shapes differ.")
    finite = bool(torch.isfinite(reference).all() and torch.isfinite(actual).all())
    if not finite:
        raise FloatingPointError("Nonfinite reference or NPU outputs.")
    agreement = reference.argmax(dim=-1) == actual.argmax(dim=-1)
    difference = (actual - reference).abs()
    return {
        "finite": finite,
        "raw_allclose": bool(torch.allclose(actual, reference, rtol=0.01, atol=0.01)),
        "max_abs_diff": difference.max().item(),
        "mean_abs_diff": difference.mean().item(),
        "top1_agreement_count": int(agreement.sum().item()),
        "positions": agreement.numel(),
        "last_position_top1_agrees": bool(agreement[0, -1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("Eager", "Compile"), required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("profiles_2026.6.0b0"))
    args = parser.parse_args()
    if version("furiosa-torch") != "2026.6.0b0":
        raise RuntimeError("Activate the new Furiosa Torch 2026.6.0b0 environment.")

    import torch
    import torch.furiosa
    from torch.furiosa import config, profiler

    # 2026.6 defaults to a whole chip (8 PEs). Choose the study's 1-PE setting
    # explicitly before allocations or querying fusion. A PE-level API warning
    # is expected; this is the documented control for this experimental setting.
    torch.furiosa.set_fusion(1)
    fusion = torch.furiosa.get_fusion()
    if fusion.num_fusion != 1:
        raise RuntimeError(f"Expected one PE, got {fusion}")
    print("Effective fusion:", fusion, flush=True)

    # Prefer the repository's existing GPT-2 module; flat remote execution
    # continues to find the module beside this script.
    gpt2_dir = Path(__file__).resolve().parents[2] / "experiments" / "gpt2"
    if (gpt2_dir / "gpt2_workload.py").is_file():
        sys.path.insert(0, str(gpt2_dir))
    import gpt2_workload
    from gpt2_workload import MODEL_ID, MODEL_REVISION, build_gpt2_pair, make_gpt2_inputs
    from gpt2_token_gap_diagnostic import load_samples

    manifest = Path(gpt2_workload.__file__).with_name("gpt2_fixed_inputs_seq64.json")
    samples = load_samples(manifest, MODEL_ID, MODEL_REVISION)
    print("Loading the same pretrained GPT-2 revision...", flush=True)
    reference_fp32, model = build_gpt2_pair()
    reference_bf16 = copy.deepcopy(model).eval()
    checks = []
    first_cpu_inputs = first_npu_inputs = None

    with torch.inference_mode(), config.cpu_fallback(False):
        model = model.to("furiosa:0")
        run = model if args.mode == "Eager" else torch.compile(
            model, backend=torch.furiosa.backend, mode="default", fullgraph=True, dynamic=False)

        for index, sample in enumerate(samples):
            name = str(sample.get("name", sample.get("id", f"input_{index + 1}")))
            cpu_inputs = make_gpt2_inputs(sample)
            expected_fp32 = reference_fp32(**cpu_inputs).detach().cpu()
            expected_bf16 = reference_bf16(**cpu_inputs).detach().cpu()
            npu_inputs = {key: value.to("furiosa:0") for key, value in cpu_inputs.items()}
            print(f"Checking {args.mode}: {name}...", flush=True)
            actual = run(**npu_inputs).detach().cpu()
            if actual.dtype != torch.bfloat16:
                raise TypeError("Expected BF16 NPU logits.")
            row = {"input": name, "input_ids_sha256": sample["input_ids_sha256"],
                   "vs_CPU_FP32": compare(expected_fp32, actual, torch),
                   "vs_CPU_BF16": compare(expected_bf16, actual, torch)}
            checks.append(row)
            print(json.dumps(row), flush=True)
            if index == 0:
                first_cpu_inputs, first_npu_inputs = cpu_inputs, npu_inputs

        print("Warming up the first fixed input: 10 calls outside the trace...", flush=True)
        for _ in range(10):
            run(**first_npu_inputs).detach().cpu()

        args.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        trace = args.output_dir / f"gpt2_{args.mode.lower()}_{stamp}.json"
        metadata = trace.with_suffix(".metadata.json")
        if trace.exists() or metadata.exists():
            raise FileExistsError("A result with this timestamp already exists.")
        print("Recording three warm iterations and one separate H2D diagnostic...", flush=True)
        with profiler.Profiler(str(trace)):
            for index in range(3):
                with profiler.RecordFunction(f"warm-forward-plus-output/{index}"):
                    with profiler.RecordFunction("model-forward"):
                        output = run(**first_npu_inputs)
                    with profiler.RecordFunction("output-copy"):
                        profiled_cpu = output.detach().cpu()
            with profiler.RecordFunction("separate-end-to-end-diagnostic"):
                with profiler.RecordFunction("input-copy"):
                    copied = {key: value.to("furiosa:0") for key, value in first_cpu_inputs.items()}
                with profiler.RecordFunction("e2e-model-forward"):
                    output = run(**copied)
                with profiler.RecordFunction("e2e-output-copy"):
                    e2e_cpu = output.detach().cpu()
        if not bool(torch.isfinite(profiled_cpu).all() and torch.isfinite(e2e_cpu).all()):
            raise FloatingPointError("A profiled output contains NaN or infinity.")

    report = {
        "status": "profile_captured", "mode": args.mode, "trace": str(trace.resolve()),
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "furiosa_torch": version("furiosa-torch"), "torch": torch.__version__,
        "transformers": version("transformers"), "device": "furiosa:0", "dtype": "bfloat16",
        "pe_fusion": fusion.num_fusion, "fusion": repr(fusion),
        "batch_size": 1, "sequence_length": 64, "use_cache": False, "cpu_fallback": False,
        "warmup_calls": 10, "profiled_warm_iterations": 3, "NPU_profile_detail": "info",
        "profile_input_ids_sha256": samples[0]["input_ids_sha256"],
        "profile_scope": "Warm forward and output copy; input transfer appears only in a separate labelled diagnostic",
        "cache_policy": "Existing persistent SDK cache reused; initial calls and compilation outside trace",
        "numerical_acceptance": "not_assigned; finite raw allclose failures remain recorded",
        "checks": checks,
        "limitation": "Profiling overhead affects wall times. Use unprofiled runs for latency comparisons. Device-event contents still require inspection.",
    }
    with metadata.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("TRACE:", trace.resolve(), flush=True)
    print("METADATA:", metadata.resolve(), flush=True)
    print("Profile captured. No overall numerical correctness pass assigned.", flush=True)


if __name__ == "__main__":
    main()
