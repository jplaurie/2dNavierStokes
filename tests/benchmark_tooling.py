#!/usr/bin/env python3
"""Validate benchmark measurements and calibration without timing assertions."""
import importlib.util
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


if __name__=="__main__":
    unittest.main()
