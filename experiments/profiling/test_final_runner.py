"""CPU-only checks of scheduling, aggregation and result preservation.

These tests use synthetic timing reports and do not validate NPU inference.
"""

import copy
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import finish_project
import run_experiments


def fake_reports():
    reports = []
    for trial in (1, 2, 3):
        for mode in ("Eager", "Compile"):
            reports.append({
                "phase": "benchmark", "model": "gpt2", "mode": mode,
                "trial": trial, "pid": trial * 10 + (mode == "Compile"),
                "created_utc": str(trial), "status": "completed", "fusion_verified": True,
                "effective_fusion": {"num_fusion": 1}, "requested_pe_fusion": 1,
                "sources_sha256": {"source": "fixed"}, "environment": {"sdk": "fixture"},
                "cases": [{
                    "name": f"input_{i}", "input_ids_sha256": f"hash_{i}",
                    "input_signature": {"input_ids": {"shape": [1, 64], "dtype": "int32"}},
                    "samples_ms": [float((10 if mode == "Eager" else 2) + trial + i)] * 50,
                    "initial_output_float32_sha256": mode,
                    "last_output_exact_match_to_initial": True,
                } for i in range(5)],
            })
    return reports


class FinalRunnerTests(unittest.TestCase):
    def test_schedule(self):
        jobs = run_experiments.make_jobs("gpt2-trials", 3)
        self.assertEqual([(j["trial"], j["mode"]) for j in jobs],
                         [(1, "Eager"), (1, "Compile"), (2, "Compile"),
                          (2, "Eager"), (3, "Eager"), (3, "Compile")])

    def test_aggregation_and_rejections(self):
        reports = fake_reports()
        summary = run_experiments.build_summary(reports, 3, 50)
        self.assertEqual(len(summary), 5)
        self.assertEqual(sum(m["total_timings"] for item in summary
                             for m in item["modes"].values()), 1500)
        self.assertEqual(summary[0]["modes"]["Eager"]["trial_means_ms"], [11, 12, 13])
        self.assertEqual(summary[0]["modes"]["Eager"]["between_process_stddev_of_trial_means_ms"], 1)
        self.assertEqual(summary[0]["compile_speedup_ratio_of_pooled_means"], 3)
        variants = []
        variants.append(reports[:-1])
        for field, value in (("sources_sha256", {"source": "changed"}),
                             ("environment", {"sdk": "changed"})):
            bad = copy.deepcopy(reports)
            bad[0][field] = value
            variants.append(bad)
        bad = copy.deepcopy(reports)
        bad[0]["cases"][0]["input_ids_sha256"] = "changed"
        variants.append(bad)
        bad = copy.deepcopy(reports)
        bad[0]["cases"][0]["samples_ms"][0] = -1
        variants.append(bad)
        bad = copy.deepcopy(reports)
        bad[0]["cases"].pop()
        variants.append(bad)
        for reports in variants:
            with self.subTest(variant=len(reports)):
                with self.assertRaises(ValueError):
                    run_experiments.build_summary(reports, 3, 50)

    def test_six_actual_processes_and_export_archive(self):
        package = Path(__file__).parent
        fake_worker = '''import argparse,json,os
from datetime import datetime,timezone
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--mode');p.add_argument('--trial',type=int);p.add_argument('--output')
a,_=p.parse_known_args()
assert os.environ['FURIOSA_TORCH_PROFILE']=='error'
r={'phase':'benchmark','model':'gpt2','mode':a.mode,'trial':a.trial,'pid':os.getpid(),
'created_utc':datetime.now(timezone.utc).isoformat(),'status':'completed','fusion_verified':True,
'effective_fusion':{'num_fusion':1},'requested_pe_fusion':1,
'sources_sha256':{'source':'fixed'},'environment':{'sdk':'fixture'},'cases':[]}
for i in range(5):
 r['cases'].append({'name':f'input_{i}','input_ids_sha256':f'hash_{i}',
 'input_signature':{'input_ids':{'shape':[1,64],'dtype':'int32'}},
 'samples_ms':[float((10 if a.mode=='Eager' else 2)+a.trial+i)]*50,
 'initial_output_float32_sha256':a.mode,'last_output_exact_match_to_initial':True})
Path(a.output).write_text(json.dumps(r))
'''
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            root.mkdir()
            shutil.copyfile(package / "run_experiments.py", root / "run_experiments.py")
            (root / "experiment_worker.py").write_text(fake_worker)
            output = root / "results"
            process = subprocess.run([sys.executable, str(root / "run_experiments.py"),
                                      "gpt2-trials", "--project-root", str(root),
                                      "--out-dir", str(output)],
                                     capture_output=True, text=True, timeout=30)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(len({j["pid"] for j in manifest["jobs"]}), 6)
            finish_project.write_report(output)
            self.assertTrue((output / "timing_summary.csv").is_file())
            report = (output / "report.md").read_text()
            self.assertIn("Numerical acceptance is not assigned", report)
            with redirect_stdout(io.StringIO()):
                archive = finish_project.archive_project(root, "fixture")
            with tarfile.open(archive) as handle:
                self.assertIn("project/results/report.md", handle.getnames())
            expected = archive.with_name(archive.name + ".sha256").read_text().split()[0]
            self.assertEqual(expected, hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_error_still_preserves_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            root.mkdir()
            for name in ("gpt2_workload.py", "gpt2_token_gap_diagnostic.py", "gpt2_fixed_inputs_seq64.json"):
                (root / name).write_text("fixture")
            versions = lambda name: "2026.6.0b0" if name == "furiosa-torch" else "5.15.0"
            with mock.patch("importlib.metadata.version", side_effect=versions), \
                 mock.patch.object(run_experiments, "main", side_effect=RuntimeError("simulated NPU failure")), \
                 mock.patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)), \
                 mock.patch.object(sys, "argv", ["finish_project.py", "--project-root", str(root)]), \
                 redirect_stdout(io.StringIO()):
                previous = Path.cwd()
                try:
                    with self.assertRaises(SystemExit):
                        finish_project.main()
                finally:
                    import os
                    os.chdir(previous)
            state = json.loads(next(root.glob("final_run_*.json")).read_text())
            self.assertEqual(state["status"], "execution_failed")
            self.assertIn("simulated NPU failure", state["error"]["message"])
            archive = next(root.parent.glob("project-final-*.tar.gz"))
            with tarfile.open(archive) as handle:
                self.assertTrue(any(n.endswith("gpt2_workload.py") for n in handle.getnames()))


if __name__ == "__main__":
    unittest.main()
