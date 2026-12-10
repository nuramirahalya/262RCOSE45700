"""Run profiling, independent GPT-2 trials, or a SmallCNN PE sweep serially.

Every job is a new Python subprocess. The runner never upgrades packages,
changes model files, clears the compiler cache, or kills unrelated processes.
"""

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def make_jobs(phase, trials):
    jobs = []
    if phase in ("profile", "all"):
        for model in ("gpt2", "smallcnn"):
            for mode in ("Eager", "Compile"):
                jobs.append({"phase": "profile", "model": model, "mode": mode, "pe": 1, "trial": 1})
    if phase in ("gpt2-trials", "all"):
        for trial in range(1, trials + 1):
            for mode in (("Eager", "Compile") if trial % 2 else ("Compile", "Eager")):
                jobs.append({"phase": "benchmark", "model": "gpt2", "mode": mode, "pe": 1, "trial": trial})
    if phase in ("pe-sweep", "all"):
        # Rotate fusion order between trials to reduce a simple time/order confound.
        for trial in range(1, trials + 1):
            order = [1, 2, 4]
            shift = (trial - 1) % len(order)
            order = order[shift:] + order[:shift]
            for pe in order:
                for mode in (("Eager", "Compile") if (trial + pe) % 2 == 0 else ("Compile", "Eager")):
                    jobs.append({"phase": "benchmark", "model": "smallcnn", "mode": mode, "pe": pe, "trial": trial})
    return jobs


def stop_child(process):
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait()


def launch_job(command, log_path, timeout, environment):
    """Stream a child's log without allowing a silent child to defeat timeout."""
    with log_path.open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=(os.name == "posix"))
        started, heartbeat = time.monotonic(), time.monotonic()
        try:
            with log_path.open() as reader:
                while True:
                    output = reader.read()
                    if output:
                        print(output, end="", flush=True)
                    code = process.poll()
                    if code is not None:
                        print(reader.read(), end="", flush=True)
                        return code, process.pid
                    if time.monotonic() - started > timeout:
                        stop_child(process)
                        raise TimeoutError(f"Worker exceeded {timeout}s; only its process group was stopped.")
                    if time.monotonic() - heartbeat >= 30:
                        print(f"  Worker {process.pid} still running ({time.monotonic() - started:.0f}s); log: {log_path}", flush=True)
                        heartbeat = time.monotonic()
                    time.sleep(0.25)
        except BaseException:
            stop_child(process)
            raise


def build_summary(worker_reports, expected_trials, expected_runs):
    groups = defaultdict(dict)
    for report in worker_reports:
        if report["phase"] != "benchmark":
            continue
        if report["model"] == "gpt2" and len(report["cases"]) != 5:
            raise ValueError("Expected all five fixed GPT-2 inputs in every worker.")
        if report["status"] != "completed" or not report["fusion_verified"]:
            raise ValueError("Cannot summarize incomplete or unverified benchmark jobs.")
        if report["effective_fusion"]["num_fusion"] != report["requested_pe_fusion"]:
            raise ValueError("Effective PE configuration disagrees with the request.")
        for case in report["cases"]:
            key = (report["model"], report["requested_pe_fusion"], case["name"])
            mode_group = groups[key].setdefault(report["mode"], [])
            mode_group.append((report, case))
    results = []
    for (model, pe, name), modes in sorted(groups.items()):
        if set(modes) != {"Eager", "Compile"}:
            raise ValueError("Both Eager and Compile results are required for each comparison.")
        entries = [entry for group in modes.values() for entry in group]
        hashes = {case.get("input_ids_sha256", case.get("input_float32_sha256")) for _, case in entries}
        signatures = {json.dumps(case["input_signature"], sort_keys=True) for _, case in entries}
        sources = {json.dumps(report["sources_sha256"], sort_keys=True) for report, _ in entries}
        versions = {json.dumps(report["environment"], sort_keys=True) for report, _ in entries}
        if len(hashes) != 1 or None in hashes or len(signatures) != 1 or len(sources) != 1 or len(versions) != 1:
            raise ValueError(f"Inputs, source files or environment changed across {model}/{name}/PE{pe}.")
        result = {"model": model, "pe_fusion": pe, "input": name,
                  "input_sha256": next(iter(hashes)), "modes": {}}
        for mode, group in modes.items():
            group.sort(key=lambda entry: entry[0]["trial"])
            if len(group) != expected_trials or len({r["trial"] for r, _ in group}) != expected_trials:
                raise ValueError(f"Expected {expected_trials} distinct trials for {model}/{name}/{mode}.")
            if len({(r["pid"], r["created_utc"]) for r, _ in group}) != expected_trials:
                raise ValueError("Trial reports do not identify distinct process instances.")
            if any(len(case["samples_ms"]) != expected_runs for _, case in group):
                raise ValueError("Incorrect number of samples in a trial.")
            values = [x for _, case in group for x in case["samples_ms"]]
            if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in values):
                raise ValueError("Invalid raw timing value.")
            means = [statistics.mean(case["samples_ms"]) for _, case in group]
            output_hashes = {case["initial_output_float32_sha256"] for _, case in group}
            result["modes"][mode] = {
                "independent_process_trials": expected_trials,
                "timed_calls_per_trial": expected_runs, "total_timings": len(values),
                "trial_pids": [report["pid"] for report, _ in group],
                "trial_means_ms": means, "pooled_mean_ms": statistics.mean(values),
                "between_process_stddev_of_trial_means_ms": statistics.stdev(means) if len(means) > 1 else None,
                "initial_output_hashes_identical_across_trials": len(output_hashes) == 1,
                "all_last_outputs_match_initial": all(case["last_output_exact_match_to_initial"] for _, case in group),
            }
        result["compile_speedup_ratio_of_pooled_means"] = (
            result["modes"]["Eager"]["pooled_mean_ms"] / result["modes"]["Compile"]["pooled_mean_ms"])
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("profile", "gpt2-trials", "pe-sweep", "all"))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--profile-iterations", type=int, default=3)
    parser.add_argument("--profile-detail", choices=("info", "trace"), default="info")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-worker timeout in seconds.")
    args = parser.parse_args()
    if min(args.trials, args.runs, args.warmup, args.profile_iterations, args.timeout) < 1:
        parser.error("All counts and the timeout must be positive.")
    root = args.project_root.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = (args.out_dir or root / "controlled_results" / f"{args.phase}_{stamp}").resolve()
    directory.mkdir(parents=True, exist_ok=False)
    worker = Path(__file__).with_name("experiment_worker.py").resolve()
    jobs = make_jobs(args.phase, args.trials)
    manifest = {"status": "running", "phase": args.phase, "project_root": str(root),
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "fresh_process_per_job": True,
                "cache_policy": "Existing persistent SDK cache shared and preserved; warm timings only",
                "jobs": []}
    reports = []

    def save():
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")

    save()
    print(f"OUTPUT DIRECTORY: {directory}", flush=True)
    print(f"Running {len(jobs)} jobs sequentially. Existing models/packages retained; SDK compiler cache reused.", flush=True)
    try:
        for index, job in enumerate(jobs, 1):
            stem = f"{index:02d}_{job['phase']}_{job['model']}_pe{job['pe']}_{job['mode'].lower()}_trial{job['trial']}"
            output, log = directory / f"{stem}.json", directory / f"{stem}.log"
            command = [sys.executable, "-u", str(worker), "--project-root", str(root),
                       "--model", job["model"], "--mode", job["mode"], "--pe", str(job["pe"]),
                       "--phase", job["phase"], "--trial", str(job["trial"]), "--output", str(output),
                       "--runs", str(args.runs), "--warmup", str(args.warmup),
                       "--profile-iterations", str(args.profile_iterations), "--profile-detail", args.profile_detail]
            record = {**job, "status": "running", "output": str(output), "log": str(log), "command": command}
            manifest["jobs"].append(record)
            save()
            print(f"\nJOB {index}/{len(jobs)}: {stem}", flush=True)
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            if job["phase"] == "profile":
                environment["FURIOSA_TORCH_PROFILE"] = args.profile_detail
            else:
                environment["FURIOSA_TORCH_PROFILE"] = "error"
            code, pid = launch_job(command, log, args.timeout, environment)
            record.update({"pid": pid, "return_code": code})
            if code != 0:
                record["status"] = "failed"
                save()
                raise RuntimeError(f"Worker failed; inspect {log}. Remaining jobs were not started.")
            report = json.loads(output.read_text())
            if report.get("status") != "completed":
                raise RuntimeError("Worker exited without a completed result report.")
            reports.append(report)
            record["status"] = "completed"
            save()
            if job["phase"] == "profile":
                for case in report["cases"]:
                    if (case.get("device_timeline_status") != "recognized_NPU_task_events"
                            or case.get("trace_iteration_windows") != args.profile_iterations):
                        raise RuntimeError("Trace captured, but device Task events or iteration windows were not recognized. "
                                           "Inspect the trace_summary event inventory before collecting more profiles.")
        summary = {
            "status": "completed", "phase": args.phase,
            "numerical_acceptance": "GPT-2 diagnostics retained; no overall numerical correctness pass assigned",
            "timing_scope": "Forward plus BF16 output copy to CPU; input transfer excluded",
            "cache_policy": manifest["cache_policy"],
            "benchmarks": build_summary(reports, args.trials, args.runs),
            "profiles": [{"model": r["model"], "mode": r["mode"], "effective_fusion": r["effective_fusion"],
                          "trace": c["trace_path"], "trace_summary": c["trace_summary_path"]}
                         for r in reports if r["phase"] == "profile" for c in r["cases"]],
        }
        (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        manifest["status"] = "completed"
        save()
    except (Exception, KeyboardInterrupt) as error:
        manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "stopped_after_error"
        manifest["error"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    for item in summary["benchmarks"]:
        print(f"{item['model']} / {item['input']} / PE{item['pe_fusion']}: "
              f"Eager={item['modes']['Eager']['pooled_mean_ms']:.3f} ms, "
              f"Compile={item['modes']['Compile']['pooled_mean_ms']:.3f} ms, "
              f"speedup={item['compile_speedup_ratio_of_pooled_means']:.3f}x", flush=True)
    print(f"\nCOMPLETED: {directory / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
