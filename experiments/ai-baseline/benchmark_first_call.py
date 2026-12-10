"""Measure one SmallCNN execution mode per fresh process on Furiosa RNGD."""

import argparse
import json
import statistics
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("eager", "compile"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Output file already exists: {args.output}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    import torch
    import furiosa.torch
    from furiosa.torch import config
    from models.project_models import build_model_pair, make_input

    warmup_calls = 10
    timed_calls = 50
    tolerance = 0.01
    device = "furiosa:0"
    reference, model = build_model_pair("smallcnn", seed=42)
    cpu_input = make_input("smallcnn", batch=1, seed=43)

    with config.context(cache_dir=None), config.cpu_fallback(False), torch.inference_mode():
        expected = reference(cpu_input).float()
        model = model.to(device)
        npu_input = cpu_input.to(device)

        compile_setup_ms = 0.0
        run_model = model
        if args.mode == "compile":
            start = perf_counter()
            run_model = torch.compile(
                model, backend=furiosa.torch.backend, mode="default"
            )
            compile_setup_ms = (perf_counter() - start) * 1000

        start = perf_counter()
        first_output = run_model(npu_input).detach().cpu()
        first_call_ms = (perf_counter() - start) * 1000

        actual = first_output.float()
        if not torch.allclose(actual, expected, rtol=tolerance, atol=tolerance):
            max_diff = (actual - expected).abs().max().item()
            raise SystemExit(f"{args.mode} CPU reference check failed: max diff={max_diff}")

        for _ in range(warmup_calls):
            run_model(npu_input).detach().cpu()

        samples = []
        for _ in range(timed_calls):
            start = perf_counter()
            run_model(npu_input).detach().cpu()
            samples.append((perf_counter() - start) * 1000)

    report = {
        "model": "SmallCNN",
        "mode": args.mode,
        "batch_size": 1,
        "device": device,
        "dtype": "bfloat16",
        "model_seed": 42,
        "input_seed": 43,
        "cpu_fallback": False,
        "furiosa_artifact_cache": "disabled via config.context(cache_dir=None)",
        "cpu_reference_passed": True,
        "rtol": tolerance,
        "atol": tolerance,
        "compile_setup_ms": compile_setup_ms,
        "first_call_ms": first_call_ms,
        "warmup_calls": warmup_calls,
        "timed_calls": timed_calls,
        "warm_samples_ms": samples,
        "warm_mean_ms": statistics.mean(samples),
        "timing_scope": "Inputs and model on NPU before timing; output copy to CPU included",
        "torch_version": torch.__version__,
        "furiosa_torch_version": version("furiosa-torch"),
    }

    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Saved {args.mode} measurements to {args.output}")


if __name__ == "__main__":
    main()
