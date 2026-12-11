#!/usr/bin/env python3
"""Validate benchmark measurements and calibration without timing assertions."""
import importlib.util
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("benchmarks",ROOT/"benchmarks/run_benchmarks.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class BenchmarkTests(unittest.TestCase):
    def test_result_validation(self):
        good="CHECKSUM,0.5\nBENCHMARK,CPU,64,64,10,0.2,0.02\n"
        self.assertEqual(module.parse_result(good)["checksum"],"0.5")
        for bad in [good.replace("0.2,0.02","nan,0.02"),
                    good.replace("0.2,0.02","0.2,0.03"),
                    good.replace("CHECKSUM,0.5\n",""),
                    good.replace("CHECKSUM,0.5","CHECKSUM,nan")]:
            with self.assertRaises(RuntimeError):
                module.parse_result(bad)

    def test_calibration_and_configuration(self):
        def run(*args):
            return {"seconds":str(args[3]*.01)}
        with patch.object(module,"run_once",side_effect=run):
            steps,warmup=module.calibrated_steps("cpu",Path("benchmark"),64,2,2,4,1.0,3,2.0)
        self.assertEqual((steps,warmup),(100,200))
        command=module.command_for("cuda",Path("benchmark"),64,10,20,2,4,True,"measure")
        self.assertEqual(command[-3:],["1","1","measure"])
        mpi=module.command_for("mpi",Path("benchmark"),64,10,20,2,4)
        self.assertIn("mpirun",mpi)
        self.assertEqual(mpi[-3:],["1","0","estimate"])

    def test_thread_pools_can_share_the_process_mask(self):
        with patch.object(module, "cpu_topology", return_value=[[0, 4], [1, 5]]), \
                patch.object(module.shutil, "which", return_value="/usr/bin/taskset"), \
                patch.dict(os.environ, {"OMP_PLACES": "cores", "GOMP_CPU_AFFINITY": "0"}):
            cpu = module.command_for("cpu", Path("benchmark"), 64, 10, 2, 2, 2)
            self.assertEqual(cpu[:3], ["taskset", "--cpu-list", "0,1"])
            self.assertEqual(module.cpu_mask(3), [0, 1, 4])
            environment = module.benchmark_environment(2)
            self.assertEqual(environment["OMP_PROC_BIND"], "FALSE")
            self.assertEqual(environment["OMP_NUM_THREADS"], "2")
            self.assertNotIn("OMP_PLACES", environment)
            self.assertNotIn("GOMP_CPU_AFFINITY", environment)

    def test_calibration_probe_cap(self):
        calls = []
        def probe(*args):
            calls.append(args[3])
            return {"seconds":str(args[3]*1e-10)}
        with patch.object(module,"run_once",side_effect=probe):
            steps,warmup=module.calibrated_steps("serial",Path("benchmark"),16,2,1,1,1.0,3)
        self.assertLessEqual(max(calls),1_000_000)
        self.assertEqual((steps,warmup),(1_000_000,1_000_000))

    def test_duplicate_configurations_fail_before_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output=Path(temporary)/"results.csv"
            metadata=Path(temporary)/"system.json"
            for arguments in (["--backends","serial","serial"],
                              ["--resolutions","16","16"],
                              ["--cpu-thread-counts","1","1"]):
                process=subprocess.run([sys.executable,str(ROOT/"benchmarks/run_benchmarks.py"),
                    *arguments,"--output",str(output),"--metadata",str(metadata)],capture_output=True,text=True)
                self.assertNotEqual(process.returncode,0)
                self.assertIn("duplicate",process.stderr)
                self.assertFalse(output.exists())
                self.assertFalse(metadata.exists())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is optional")
    def test_plot_rejects_incomplete_and_duplicate_trials(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            source=directory/"results.csv"
            metadata=directory/"system.json"
            metadata.write_text(json.dumps(dict(status="complete",trials=2,resolutions=[16,32],
                                               cpu_model="test CPU",gpu="none")))
            rows=[dict(backend="CPU serial",cpu_threads=1,mpi_ranks=1,cuda_graph=0,
                       resolution=n,trial=trial,seconds_per_step=.001)
                  for n in (16,32) for trial in (1,2)]
            environment=dict(os.environ,MPLBACKEND="Agg",MPLCONFIGDIR=str(directory/"matplotlib"))
            for name,selected,error in [("valid",rows,None),("duplicate",rows+[rows[0]],"duplicate benchmark trial"),
                                        ("truncated",rows[:-1],"incomplete trial count"),
                                        ("missing_resolution",rows[:2],"missing a requested resolution")]:
                with source.open("w",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(selected)
                prefix=directory/name
                process=subprocess.run([sys.executable,str(ROOT/"benchmarks/plot_benchmarks.py"),
                    "--input",str(source),"--metadata",str(metadata),"--output-prefix",str(prefix)],
                    env=environment,capture_output=True,text=True)
                if error is None:
                    self.assertEqual(process.returncode,0,process.stderr)
                    self.assertTrue(prefix.with_suffix(".png").is_file())
                    self.assertTrue(all(line == line.rstrip() for line in prefix.with_suffix(".svg").read_text().splitlines()))
                else:
                    self.assertNotEqual(process.returncode,0)
                    self.assertIn(error,process.stderr)
                    self.assertFalse(prefix.with_suffix(".png").exists())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is optional")
    def test_plot_counts_additional_trials_only_at_the_recorded_point(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "results.csv"
            metadata = directory / "system.json"
            metadata.write_text(json.dumps({
                "status": "complete", "trials": 2, "resolutions": [128, 256],
                "cpu_model": "test CPU", "gpu": "none",
                "additional_trials": [{"backend": "CPU/OpenMP", "workers": 12,
                                       "cuda_graph": 0, "resolution": 128, "trials": 1}],
            }))
            rows = [{"backend": "CPU/OpenMP", "cpu_threads": 12, "mpi_ranks": 1,
                     "resolution": n, "trial": trial, "seconds_per_step": .001}
                    for n in (128, 256) for trial in (1, 2)]
            extra = dict(rows[0], trial=3)
            environment = dict(os.environ, MPLBACKEND="Agg",
                               MPLCONFIGDIR=str(directory / "matplotlib"))
            command = [sys.executable, str(ROOT / "benchmarks/plot_benchmarks.py"),
                       "--input", str(source), "--metadata", str(metadata),
                       "--output-prefix", str(directory / "chart")]
            for extra_rows in ([extra], [dict(extra, resolution=256)], []):
                with source.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows + extra_rows)
                result = subprocess.run(command, env=environment, capture_output=True, text=True)
                if extra_rows == [extra]:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("incomplete trial count", result.stderr)


if __name__=="__main__":
    unittest.main()
