"""Check GPT-2 CPU mask equivalence after the Transformers 5.15.0 upgrade.

Compares the standard 2-D padding mask with the existing CPU-prepared 4-D
causal mask for the same five inputs, in FP32 and BF16. This does not run
on the NPU or assign NPU numerical acceptance.
AI assistance: ChatGPT helped draft this script.
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("gpt2_checks_transformers515"))
    args = parser.parse_args()
    if version("transformers") != "5.15.0":
        raise RuntimeError("Activate the Transformers 5.15.0 environment.")

    import torch

    # Supports experiments/profiling/ in the repository and the original
    # flat /root/furiosa-project working directory.
    gpt2_dir = Path(__file__).resolve().parents[2] / "experiments" / "gpt2"
    if (gpt2_dir / "gpt2_workload.py").is_file():
        sys.path.insert(0, str(gpt2_dir))
    import gpt2_workload as workload
    from gpt2_token_gap_diagnostic import load_samples

    source = Path(workload.__file__).resolve()
    manifest = source.with_name("gpt2_fixed_inputs_seq64.json")
    samples = load_samples(manifest, workload.MODEL_ID, workload.MODEL_REVISION)
    print("Loading the same fixed GPT-2 checkpoint on CPU...", flush=True)
    reference_fp32, reference_bf16 = workload.build_gpt2_pair()
    attention = getattr(reference_fp32.model.config, "_attn_implementation", None)
    if attention != "eager":
        raise ValueError(f"Expected unchanged attention implementation 'eager', got {attention!r}.")
    report = {
        "purpose": "CPU check of the prepared-mask rewrite after a library upgrade",
        "device": "cpu", "transformers": version("transformers"), "torch": torch.__version__,
        "model_id": workload.MODEL_ID, "revision": workload.MODEL_REVISION,
        "attention_implementation": attention, "batch_size": 1, "sequence_length": 64,
        "model_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "rtol": 1e-5, "atol": 1e-5, "checks": [],
        "scope": "Mask equivalence within each CPU precision; not a CPU/NPU or cross-version correctness pass",
    }
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            name = str(sample.get("name", sample.get("id", f"input_{index + 1}")))
            print("Checking input:", name, flush=True)
            prepared = workload.make_gpt2_inputs(sample)
            standard = dict(prepared)
            standard["attention_mask"] = torch.tensor(sample["attention_mask"], dtype=torch.int64)
            for precision, model in (("FP32", reference_fp32), ("BF16", reference_bf16)):
                standard_output = model(**standard).detach().cpu()
                prepared_output = model(**prepared).detach().cpu()
                if standard_output.shape != prepared_output.shape:
                    raise ValueError("Standard and prepared-mask output shapes differ.")
                a, b = standard_output.float(), prepared_output.float()
                finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                check = {
                    "input": name, "input_ids_sha256": sample["input_ids_sha256"],
                    "precision": precision, "output_shape": list(a.shape),
                    "output_dtype": str(prepared_output.dtype), "finite": finite,
                    "outputs_close": finite and bool(torch.allclose(b, a, rtol=1e-5, atol=1e-5)),
                    "max_abs_diff": (b - a).abs().max().item() if finite else None,
                }
                report["checks"].append(check)
                print(json.dumps(check), flush=True)

    passed = all(row["outputs_close"] for row in report["checks"])
    report["status"] = "passed" if passed else "failed"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = args.output_dir / f"gpt2_cpu_mask_{stamp}.json"
    with path.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print("Saved:", path.resolve(), flush=True)
    if not passed:
        raise SystemExit("CPU mask-equivalence check failed; inspect results before NPU comparisons.")
    print("SUCCESS: all five inputs passed CPU mask-equivalence checks in FP32 and BF16.", flush=True)
    print("NPU numerical acceptance remains a separate check.", flush=True)


if __name__ == "__main__":
    main()
