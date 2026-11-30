#!/usr/bin/env python3
"""Compare sparse sampling with dense observations, restarts, and legacy migration."""
import argparse
import csv
import math
import shutil
from pathlib import Path
import tempfile

from regression import parameters, run, field, checkpoint

COLUMNS = {"spectra.csv": ("energy_spectrum", "enstrophy_spectrum"),
           "fluxes.csv": ("energy_flux", "enstrophy_flux")}


def statistics(folder):
    text = (folder / "data/restart_state.txt").read_text()
    tail = text.split("completedSteps ")[1].splitlines()
    return int(tail[0]), int(tail[2].split()[1]), tuple(float(x) for x in " ".join(tail[3:]).split())


def history(folder, name):
    result = {}
    with (folder / "output" / name).open() as stream:
        for row in csv.DictReader(stream):
            result.setdefault(round(float(row["time"]) / 0.001), []).append(row)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--candidate", nargs=argparse.REMAINDER, help="optional MPI/CUDA command")
    args = parser.parse_args()
    command = args.candidate or [args.cpu]
    with tempfile.TemporaryDirectory(prefix="ns2d-sampling-") as tmp:
        root = Path(tmp)
        initial = field(root / "initial.dat", 16, 16,
                        lambda x,y: math.sin(x)+.3*math.cos(2*y)+.2*math.sin(x+y))
        def simulate(name, steps, output, sampling):
            folder = parameters(root / name, numberOfSteps=steps, outputIntervalSteps=output,
                diagnosticSampleIntervalSteps=sampling, timeStep=.001,
                cudaGraphEnabled="true" if args.cuda_graph else "false",
                initialConditionFile=initial, forcingEnabled="true", forcingWavenumber=2,
                forcingWidth=.5, forcingAmplitude=.1)
            run(command, folder)
            return folder
        reference = simulate("reference", 23, 1, 0)
        sampled = simulate("sampled", 23, 7, 3)
        # One shared initial sample suffices for every output/sampling cadence.
        seeded = simulate("seed", 1, 1, 100)
        _, count, initial_sums = statistics(seeded)
        assert count == 1
        def check(folder, interval):
            for quantity, (name, columns) in enumerate(COLUMNS.items()):
                dense = history(reference, name)
                for step, rows in history(folder, name).items():
                    for col_index, col in enumerate(columns):
                        offset = (2*quantity+col_index)*len(rows)
                        for index, row in enumerate(rows):
                            total = initial_sums[offset+index] + sum(
                                float(dense[n][index][col]) for n in range(interval,step+1,interval))
                            expected = total/(1+step//interval)
                            assert math.isclose(float(row[col+"_average"]), expected,
                                                rel_tol=3e-11, abs_tol=1e-15), (col, step)
                            assert row[col] == dense[step][index][col]
        assert list(history(sampled, "diagnostics.csv")) == [7,14,21,23]
        assert len(list((sampled / "data").glob("vorticity_*.dat"))) == 5
        assert checkpoint(sampled, 4) == checkpoint(reference, 23)
        assert statistics(sampled)[:2] == (23,8)
        check(sampled,3)
        simulate("split",8,7,3)
        split = simulate("split",15,7,3)
        assert statistics(split) == statistics(sampled), "restart lost sums or sampling phase"
        check(split,3)
        for interval in (1,3,100):
            alternate = simulate(f"sample{interval}",23,5,interval)
            check(alternate,interval)
            if interval == 3:
                assert statistics(alternate) == statistics(sampled)
        # Default sampling remains output-event based, but sums now survive restart.
        default = simulate("default",2,1,0)
        default = simulate("default",2,1,0)
        assert statistics(default)[:2] == (4,4)
        for name, columns in COLUMNS.items():
            dense = history(reference, name)
            rows = history(default, name)
            for col in columns:
                expected = sum(float(dense[step][0][col]) for step in range(1,5))/4
                assert math.isclose(float(rows[4][0][col+"_average"]), expected, rel_tol=3e-11)
                assert rows[3][0]["segment_mean_"+col] == rows[3][0][col]
        changed = simulate("changed_interval",8,7,3)
        changed = simulate("changed_interval",2,7,2)
        assert statistics(changed)[:2] == (10,4)

        # Exercise v3 metadata and old CSV-header upgrades on a real run.
        legacy = simulate("legacy",2,1,0)
        metadata = legacy / "data/restart_state.txt"
        old = metadata.read_text().split("completedSteps ")[0].replace("ns2d_restart_v4", "ns2d_restart_v3")
        metadata.write_text(old)
        for name in COLUMNS:
            path = legacy / "output" / name
            with path.open() as stream:
                rows = [row[:-2] for row in csv.reader(stream)]
            with path.open("w",newline="") as stream:
                csv.writer(stream, lineterminator="\n").writerows(rows)
        simulate("legacy",2,1,3)
        assert statistics(legacy)[:2] == (2,1)
        for name in COLUMNS:
            assert history(legacy,name)[1][0][COLUMNS[name][0]+"_average"] == ""
        # Malformed persistent sums must fail before advancing the trajectory.
        original = metadata.read_text()
        prefix, sums = original.split("diagnosticSamples ")
        lines = sums.splitlines()
        lines[1] = "nan " + " ".join(lines[1].split()[1:])
        metadata.write_text(prefix+"diagnosticSamples "+"\n".join(lines)+"\n")
        run(command,legacy,error="invalid diagnostic restart sums")
        metadata.write_text(original.replace("completedSteps 2", "completedSteps 18446744073709551615"))
        run(command,legacy,error="overflow completed step count")
        metadata.write_text(original+"unexpected\n")
        run(command,legacy,error="unexpected diagnostic restart data")

        for counter in ("completedSteps", "diagnosticSamples"):
            altered = original.splitlines()
            altered = [counter+" -1" if line.startswith(counter+" ") else line for line in altered]
            metadata.write_text("\n".join(altered)+"\n")
            run(command,legacy,error="invalid diagnostic restart metadata")
        metadata.write_text(original)
        parameters(legacy,nx=20,ny=16,numberOfSteps=1)
        run(command,legacy,error="restart grid or aspect ratio does not match")
        # Historical physical-field restarts also establish an explicit window.
        imported = parameters(root/"physical_legacy",numberOfSteps=1,outputIntervalSteps=1,
                              diagnosticSampleIntervalSteps=3,timeStep=.001)
        (imported/"data").mkdir()
        (imported/"data/curframe.dat").write_text("5.0 2\n")
        shutil.copyfile(initial,imported/"data/w.000002")
        run(command,imported)
        restored=(imported/"data/restart_state.txt").read_text()
        assert "averagingStartTime 5\n" in restored
        assert statistics(imported)[:2] == (1,1)

    print("Sampling, stochastic trajectories, persistent averages and legacy migration passed")


if __name__ == "__main__":
    main()
