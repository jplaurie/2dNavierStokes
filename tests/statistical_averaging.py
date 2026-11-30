#!/usr/bin/env python3
"""Analytic unequal-time averages, malformed histories and correlated-series checks."""
import csv
import importlib.util
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("time_average", ROOT / "scripts/time_average.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AveragingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for filename, columns in module.QUANTITIES.items():
            with (self.root / filename).open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["time","frame","wavenumber",*columns,"segment_mean_ignored"])
                for frame,time in [(10,0),(11,1),(12,4)]:
                    for k in [2,0,1]:
                        writer.writerow([time,frame,k,time*time+k,-2*(time*time+k),-999])
        columns = ["time","frame","energy","enstrophy","energy_dissipation_drag",
                   "energy_dissipation_viscosity","enstrophy_dissipation_drag",
                   "enstrophy_dissipation_viscosity"]
        with (self.root / "diagnostics.csv").open("w",newline="") as stream:
            writer=csv.writer(stream);writer.writerow(columns)
            for frame,time in [(10,0),(11,1),(12,4)]:
                writer.writerow([time,frame,*([time*time]*6)])

    def test_unequal_time_and_burnin(self):
        result=module.average_histories(self.root)
        self.assertEqual(result["means"], [[6.5+k,-2*(6.5+k)]*2 for k in range(3)])
        self.assertEqual(module.average_histories(self.root,1,4)["means"][0][0],8.5)
        self.assertAlmostEqual(module.average_histories(self.root,averaging="samples")["means"][0][0],17/3)
        self.assertEqual(module.average_histories(self.root,1,1)["means"][0][0],1)
        for start,end in [(5,None),(4,1),(math.nan,None)]:
            with self.assertRaises(ValueError):
                module.average_histories(self.root,start,end)

    def test_invalid_frames(self):
        path=self.root/"fluxes.csv"
        original=path.read_text()
        for malformed in [original+original.splitlines()[-1]+"\n",
                          "\n".join(original.splitlines()[:-1])+"\n",
                          original.replace("16,", "nan,")]:
            path.write_text(malformed)
            with self.assertRaises(ValueError):
                module.average_histories(self.root)
        path.write_text(original.replace("4,12", "5,12"))
        with self.assertRaises(ValueError):
            module.average_histories(self.root)

    def test_cli_exports_and_irregular_uncertainty(self):
        output=self.root/"analysis"
        subprocess.run([sys.executable,str(ROOT/"scripts/time_average.py"),"--input-dir",str(self.root),
                        "--output-dir",str(output)],check=True,capture_output=True)
        summary=json.loads((output/"summary.json").read_text())
        self.assertEqual(summary["scalar_statistics"]["energy"]["selected_mean"],6.5)
        self.assertEqual(summary["scalar_statistics"]["energy"]["drift_screen"],"irregular_sampling")
        self.assertIsNone(summary["scalar_statistics"]["energy"]["standard_error_from_batch_means"])
        self.assertEqual(len((output/"averages.dat").read_text().splitlines()),4)
        again=subprocess.run([sys.executable,str(ROOT/"scripts/time_average.py"),"--input-dir",str(self.root),
                        "--output-dir",str(output)],capture_output=True)
        self.assertNotEqual(again.returncode,0)

    def test_correlation_and_short_records(self):
        rng=random.Random(419)
        values=[];value=0
        for _ in range(4096):
            value=.9*value+rng.gauss(0,1);values.append(value)
        estimate=module.estimate_series(list(range(len(values))),values)
        self.assertGreater(estimate["effective_sample_count_estimate"],80)
        self.assertLess(estimate["effective_sample_count_estimate"],500)
        self.assertIsNotNone(estimate["standard_error_from_batch_means"])
        self.assertIsNone(module.estimate_series([0,1],[1,2])["effective_sample_count_estimate"])
        self.assertIsNone(module.estimate_series(list(range(32)),[1]*32)["effective_sample_count_estimate"])

    def test_scalar_alignment_and_repeated_headers(self):
        expected = module.average_histories(self.root)
        path = self.root/"diagnostics.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines[:-1])+"\n")
        with self.assertRaisesRegex(ValueError, "different selected frames"):
            module.scalar_statistics(path,0,4,"trapezoid",expected_selection=expected)
        output = self.root/"invalid-analysis"
        process = subprocess.run([sys.executable,str(ROOT/"scripts/time_average.py"),
            "--input-dir",str(self.root),"--output-dir",str(output)],capture_output=True)
        self.assertNotEqual(process.returncode,0)
        self.assertFalse(output.exists())
        path = self.root/"spectra.csv"
        original = path.read_text().splitlines()
        # A concatenated header that swaps quantities must not silently relabel data.
        header = original[0].replace("energy_spectrum,enstrophy_spectrum", "enstrophy_spectrum,energy_spectrum")
        path.write_text("\n".join([*original[:4],header,*original[4:]])+"\n")
        with self.assertRaisesRegex(ValueError,"inconsistent repeated CSV header"):
            module.average_histories(self.root)

    def test_large_values_and_compensated_cancellation(self):
        for averaging in ("samples","trapezoid"):
            for filename in module.QUANTITIES:
                path = self.root/filename
                with path.open() as stream:
                    rows = list(csv.reader(stream))
                for row in rows[1:]:
                    row[3] = "1e308"
                    row[4] = "-1e308"
                with path.open("w",newline="") as stream:
                    csv.writer(stream).writerows(rows)
            result = module.average_histories(self.root,averaging=averaging)
            self.assertEqual(result["means"],[[1e308,-1e308]*2]*3)
        total = module.ScaledSum()
        for value in (1e16,1,-1e16):
            total.add(value)
        self.assertAlmostEqual(total.mean(3),1/3)
        estimate = module.estimate_series(list(range(32)),[0.0,1e308]*16)
        self.assertEqual(estimate["sample_mean"],5e307)
        self.assertTrue(math.isfinite(estimate["sample_standard_deviation"]))
        json.dumps(estimate,allow_nan=False)

    def test_frame_overflow_is_rejected_cleanly(self):
        path = self.root/"spectra.csv"
        path.write_text(path.read_text().replace(",10,",","+"9"*400+","))
        with self.assertRaisesRegex(ValueError,"invalid frame"):
            module.average_histories(self.root)


if __name__=="__main__":
    unittest.main()
