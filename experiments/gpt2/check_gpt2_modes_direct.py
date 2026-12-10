import json
import os
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ["FURIOSA_TORCH_PROFILE"] = "error"

import torch
import torch.furiosa
from torch.furiosa import config

torch.furiosa.set_fusion(1)
fusion = torch.furiosa.get_fusion()
if fusion.num_fusion != 1:
    raise RuntimeError(f"Expected 1 PE, got {fusion}")

from gpt2_workload import (
    MODEL_ID, MODEL_REVISION, build_gpt2_pair, make_gpt2_inputs
)
from gpt2_token_gap_diagnostic import load_samples, token_metrics

samples = load_samples(
    Path("gpt2_fixed_inputs_seq64.json"), MODEL_ID, MODEL_REVISION
)

report = {
    "status": "running",
    "model_id": MODEL_ID,
    "revision": MODEL_REVISION,
    "furiosa_torch": version("furiosa-torch"),
    "torch": torch.__version__,
    "transformers": version("transformers"),
    "pe_fusion": fusion.num_fusion,
    "fusion": repr(fusion),
    "dtype": "bfloat16",
    "cpu_fallback": False,
    "profiler_active": False,
    "batch_size": 1,
    "sequence_length": 64,
    "comparison": "Compile_vs_Eager",
    "raw_allclose_rtol": 0.01,
    "raw_allclose_atol": 0.01,
    "numerical_acceptance": "not_assigned",
    "inputs": [],
}

stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
output = Path(f"gpt2_direct_check_{stamp}.json")

with output.open("x") as handle:
    json.dump(report, handle, indent=2, allow_nan=False)

def save():
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

try:
    print("Loading existing GPT-2 weights...", flush=True)
    _, model = build_gpt2_pair()

    with torch.inference_mode(), config.cpu_fallback(False):
        model = model.eval().to("furiosa:0")
        compiled = torch.compile(
            model, backend=torch.furiosa.backend,
            mode="default", fullgraph=True, dynamic=False
        )

        for index, sample in enumerate(samples, 1):
            name = str(sample.get("name", sample.get("id", f"input_{index}")))
            print(f"\nChecking {index}/5: {name}", flush=True)

            cpu_inputs = make_gpt2_inputs(sample)
            inputs = {k: v.to("furiosa:0") for k, v in cpu_inputs.items()}

            eager = model(**inputs).detach().cpu()
            actual = compiled(**inputs).detach().cpu()

            if eager.dtype != torch.bfloat16 or actual.dtype != torch.bfloat16:
                raise TypeError("Both outputs must be BF16.")

            metrics = token_metrics(
                eager.float().numpy(), actual.float().numpy()
            )
            report["inputs"].append({
                "input": name,
                "input_ids_sha256": sample["input_ids_sha256"],
                "Compile_vs_Eager": metrics,
            })
            save()

            print(json.dumps({
                k: v for k, v in metrics.items() if k != "per_position"
            }, indent=2), flush=True)

    report["status"] = "direct_comparison_completed"
    report["all_direct_raw_allclose"] = all(
        row["Compile_vs_Eager"]["raw_outputs_close"]
        for row in report["inputs"]
    )
    save()
    print("\nAll five direct allclose checks:",
          report["all_direct_raw_allclose"], flush=True)

except (Exception, KeyboardInterrupt) as error:
    report["status"] = "execution_failed"
    report["error"] = str(error)
    save()
    print("Partial results saved:", output.resolve(), flush=True)
    raise

print("Saved:", output.resolve(), flush=True)
