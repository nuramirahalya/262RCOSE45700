"""Run final warm GPT-2 trials and archive the project, including partial results.

Run on the existing NPU host with venv-aitegin-transformers-5.15.0 activated.
AI assistance: ChatGPT helped adapt the experiment runner and prepare this file.
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path


def write_report(directory):
    summary = json.loads((directory / "summary.json").read_text())
    lines = [
        "# GPT-2 final warm timing study", "",
        "Three fresh processes per mode; five fixed inputs per process; "
        "10 untimed warm-ups and 50 timed calls per input. "
        "All jobs run sequentially at verified PE fusion 1 with profiling disabled.", "",
        "Timing includes the model forward and complete BF16 output copy to CPU. "
        "Setup, input transfer, initial calls, compilation, numerical checks and "
        "warm-up are excluded. Persistent compiler caches are reused. "
        "These are warm measurements, not controlled cold starts.", "",
        "Numerical acceptance is not assigned. Finite full-logit allclose failures "
        "are preserved in worker JSON reports. The observed timings do not "
        "establish numerical equivalence or task accuracy. "
        "Only the initial and final timed outputs are numerically checked.", "",
        "| Input | Eager mean ± between-process SD (ms) | "
        "Compile mean ± between-process SD (ms) | Eager/Compile timing ratio |",
        "|---|---:|---:|---:|",
    ]
    csv_rows = []
    count = 0
    for item in summary["benchmarks"]:
        eager, compiled = item["modes"]["Eager"], item["modes"]["Compile"]
        ratio = item["compile_speedup_ratio_of_pooled_means"]
        lines.append(
            f"| {item['input']} | {eager['pooled_mean_ms']:.6f} ± "
            f"{eager['between_process_stddev_of_trial_means_ms']:.6f} | "
            f"{compiled['pooled_mean_ms']:.6f} ± "
            f"{compiled['between_process_stddev_of_trial_means_ms']:.6f} | {ratio:.4f}× |")
        for mode, values in item["modes"].items():
            count += values["total_timings"]
            csv_rows.append({
                "input": item["input"], "input_sha256": item["input_sha256"],
                "mode": mode, "pe_fusion": item["pe_fusion"],
                "trials": values["independent_process_trials"],
                "timed_calls_per_trial": values["timed_calls_per_trial"],
                "total_timings": values["total_timings"],
                "mean_ms": values["pooled_mean_ms"],
                "between_process_sd_ms": values["between_process_stddev_of_trial_means_ms"],
                "trial_means_ms": json.dumps(values["trial_means_ms"]),
                "all_last_outputs_match_initial": values["all_last_outputs_match_initial"],
                "initial_output_hashes_identical_across_trials": values["initial_output_hashes_identical_across_trials"],
                "eager_compile_timing_ratio": ratio,
            })
    if len(summary["benchmarks"]) != 5 or count != 1500:
        raise ValueError(f"Expected five inputs and 1500 timings; found {len(summary['benchmarks'])} and {count}.")
    lines += ["", "Each cell contains 150 timings from three fresh processes. "
              "The SD is the sample standard deviation of the three process means. "
              "Timing ratios are ratios of aggregate means. "
              "The three trial means and all raw samples are retained.", "",
              "Recorded software versions, model revision, source/input hashes, "
              "process IDs, effective PE configuration, numerical diagnostics and "
              "within-mode output stability checks are in the worker JSON files.", ""]
    (directory / "report.md").write_text("\n".join(lines))
    with (directory / "timing_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


def archive_project(root, stamp):
    archive = root.parent / f"{root.name}-final-{stamp}.tar.gz"
    with tarfile.open(archive, "x:gz") as handle:
        handle.add(root, arcname=root.name)
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    checksum = archive.with_name(archive.name + ".sha256")
    checksum.write_text(f"{digest}  {archive.name}\n")
    print("\nBACKUP:", archive, flush=True)
    print("SHA256:", digest, flush=True)
    print("CHECKSUM FILE:", checksum, flush=True)
    print("DOWNLOAD ON YOUR MAC:", flush=True)
    print(f"scp -P 37020 -i ~/Downloads/korea-univ-5_key "
          f"root@eval.nxt.furiosa.ai:{archive} "
          f"root@eval.nxt.furiosa.ai:{checksum} ~/Downloads/", flush=True)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    root = args.project_root.resolve(strict=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = root / "final_results" / f"gpt2_transformers515_{stamp}"
    os.chdir(root)
    os.environ["FURIOSA_TORCH_PROFILE"] = "error"
    state = {"status": "running", "results": str(directory),
             "numerical_acceptance": "not_assigned", "created_utc": stamp}
    state_path = root / f"final_run_{stamp}.json"
    with state_path.open("x") as handle:
        handle.write(json.dumps(state, indent=2) + "\n")

    error = None
    try:
        from importlib.metadata import version
        if version("furiosa-torch") != "2026.6.0b0" or version("transformers") != "5.15.0":
            raise RuntimeError("Activate venv-aitegin-transformers-5.15.0 used for the latest successful runs.")
        from experiment_worker import find_file
        for name in ("gpt2_workload.py", "gpt2_token_gap_diagnostic.py", "gpt2_fixed_inputs_seq64.json"):
            find_file(root, name)
        freeze = root / f"environment_final_{stamp}.txt"
        with freeze.open("x") as handle:
            result = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                    stdout=handle, stderr=subprocess.STDOUT, check=False)
        state["environment_freeze_returncode"] = result.returncode
        from run_experiments import main as run_study
        previous_argv = sys.argv
        sys.argv = ["run_experiments.py", "gpt2-trials", "--project-root", str(root),
                    "--out-dir", str(directory), "--trials", "3", "--warmup", "10", "--runs", "50"]
        try:
            run_study()
        finally:
            sys.argv = previous_argv
        write_report(directory)
        state["status"] = "timing_study_completed"
        print("\nSUMMARY:", directory / "summary.json", flush=True)
        print("REPORT:", directory / "report.md", flush=True)
        print("CSV:", directory / "timing_summary.csv", flush=True)
    except (Exception, KeyboardInterrupt) as caught:
        error = caught
        state["status"] = "interrupted" if isinstance(caught, KeyboardInterrupt) else "execution_failed"
        state["error"] = {"type": type(caught).__name__, "message": str(caught)}
        print("\nStudy stopped:", repr(caught), flush=True)
    finally:
        state_path.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n")
        print("\nArchiving project files and all available results...", flush=True)
        archive_project(root, stamp)
    if error is not None:
        raise SystemExit("Backup created with partial results. See the saved error and worker log.")
    print("\nTIMING STUDY COMPLETE. Numerical correctness remains unverified.", flush=True)


if __name__ == "__main__":
    main()
