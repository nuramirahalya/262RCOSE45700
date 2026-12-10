"""Small profiler-off diagnostic after the unexpected SDK 2026.6 trace.

Uses one existing fixed input, ten warm-ups and five timed calls per mode.
This is a quick check, not the final independent-process benchmark.
AI assistance: ChatGPT helped draft this script.
"""

import json
import os
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

# Official setting to disable NPU profiling; no Profiler context is created.
os.environ["FURIOSA_TORCH_PROFILE"] = "error"


def main():
    if version("furiosa-torch") != "2026.6.0b0":
        raise RuntimeError("Activate the new 2026.6.0b0 environment.")
    import torch
    import torch.furiosa
    from torch.furiosa import config

    torch.furiosa.set_fusion(1)
    fusion = torch.furiosa.get_fusion()
    if fusion.num_fusion != 1:
        raise RuntimeError(f"Expected one PE, got {fusion}")
    # Prefer the repository's existing GPT-2 module; flat remote execution
    # continues to find the module beside this script.
    gpt2_dir = Path(__file__).resolve().parents[2] / "experiments" / "gpt2"
    if (gpt2_dir / "gpt2_workload.py").is_file():
        sys.path.insert(0, str(gpt2_dir))
    import gpt2_workload
    from gpt2_workload import MODEL_ID, MODEL_REVISION, build_gpt2_pair, make_gpt2_inputs
    from gpt2_token_gap_diagnostic import load_samples

    path = Path(gpt2_workload.__file__).with_name("gpt2_fixed_inputs_seq64.json")
    sample = load_samples(path, MODEL_ID, MODEL_REVISION)[0]
    _, model = build_gpt2_pair()
    report = {
        "purpose": "Quick unprofiled diagnostic; not the final repeatability study",
        "model_id": MODEL_ID, "revision": MODEL_REVISION,
        "input_ids_sha256": sample["input_ids_sha256"],
        "furiosa_torch": version("furiosa-torch"), "torch": torch.__version__,
        "transformers": version("transformers"),
        "device": "furiosa:0", "dtype": "bfloat16", "fusion": repr(fusion), "pe_fusion": 1,
        "cpu_fallback": False, "profiler_active": False, "NPU_profile_setting": "error",
        "batch_size": 1, "sequence_length": 64, "warmup_calls": 10, "timed_calls": 5,
        "timing_scope": "Forward plus complete BF16 output copy to CPU; input transfer excluded",
        "cache_policy": "Existing SDK compiler cache; first calls and warm-up excluded",
        "mode_order": ["Eager", "Compile"], "results": {},
        "numerical_acceptance": "not_assigned; see separate five-input numerical diagnostics",
    }
    with torch.inference_mode(), config.cpu_fallback(False):
        model = model.to("furiosa:0")
        inputs = {key: value.to("furiosa:0") for key, value in make_gpt2_inputs(sample).items()}
        compiled = torch.compile(model, backend=torch.furiosa.backend,
                                 mode="default", fullgraph=True, dynamic=False)
        for label, run in (("Eager", model), ("Compile", compiled)):
            print(f"{label}: 10 untimed warm-up calls...", flush=True)
            for _ in range(10):
                run(**inputs).detach().cpu()
            values = []
            for index in range(5):
                start = time.perf_counter_ns()
                output = run(**inputs).detach().cpu()
                elapsed = (time.perf_counter_ns() - start) / 1_000_000
                values.append(elapsed)
                print(f"{label} call {index + 1}: {elapsed:.3f} ms", flush=True)
            if output.dtype != torch.bfloat16 or not bool(torch.isfinite(output).all()):
                raise ValueError("Expected a finite BF16 output.")
            report["results"][label] = {"samples_ms": values, "mean_ms": sum(values) / len(values),
                                        "last_output_finite": True}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result_path = Path(f"gpt2_unprofiled_probe_{stamp}.json")
    with result_path.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("\nUNPROFILED DIAGNOSTIC:", flush=True)
    for mode, row in report["results"].items():
        print(f"{mode} mean: {row['mean_ms']:.3f} ms", flush=True)
    print("Saved:", result_path.resolve(), flush=True)


if __name__ == "__main__":
    main()
