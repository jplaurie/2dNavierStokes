#!/usr/bin/env python3
"""Create README-ready timing and speedup plots from benchmark CSV data."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


ORDER = ("CPU serial", "CPU/OpenMP", "MPI", "CUDA FP64", "CUDA mixed")
COLORS = {"CPU serial": "#577590", "CPU/OpenMP": "#277da1", "MPI": "#f8961e",
          "CUDA FP64": "#43aa8b", "CUDA mixed": "#d1495b"}
MARKERS = {"CPU serial": "D", "CPU/OpenMP": "o", "MPI": "s",
           "CUDA FP64": "^", "CUDA mixed": "v"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/results.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("benchmarks/system.json"))
    parser.add_argument("--output-prefix", type=Path,
                        default=Path("benchmarks/backend_scaling"))
    args = parser.parse_args()
    with args.input.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("the input file has no benchmark rows")
    metadata = json.loads(args.metadata.read_text())
    if metadata.get("status", "complete") != "complete":
        parser.error("benchmark campaign is incomplete; inspect metadata and rerun")
    if len({row.get("fftw_planning", "estimate") for row in rows}) != 1:
        parser.error("plot one FFTW planning mode at a time")

    # A thread sweep contains distinct configurations, never pooled trials.
    samples = {}
    seen_trials = set()
    for row in rows:
        backend = row["backend"]
        workers = int(row["cpu_threads"]) if backend == "CPU/OpenMP" else int(row["mpi_ranks"]) if backend == "MPI" else 1
        graph = int(row.get("cuda_graph", 0)) if backend.startswith("CUDA") else 0
        key = (backend, workers, graph)
        trial = (key, int(row["resolution"]), int(row["trial"]))
        if trial in seen_trials:
            parser.error("duplicate benchmark trial; do not pool repeated campaigns")
        seen_trials.add(trial)
        value = float(row["seconds_per_step"])
        if not value > 0 or not math.isfinite(value):
            parser.error("invalid benchmark time")
        samples.setdefault(key, {}).setdefault(int(row["resolution"]), []).append(value)
    additions = metadata.get("additional_trials", [])
    extra_trials = {
        ((entry["backend"], entry["workers"], entry["cuda_graph"]), entry["resolution"]):
            entry["trials"] for entry in additions
    }
    if len(extra_trials) != len(additions):
        parser.error("duplicate additional-trial entries in metadata")
    for key, resolutions in samples.items():
        if set(resolutions) != set(metadata["resolutions"]):
            parser.error("benchmark CSV is missing a requested resolution")
        for resolution, values in resolutions.items():
            expected = metadata["trials"] + extra_trials.pop((key, resolution), 0)
            if len(values) != expected:
                parser.error("benchmark CSV has an incomplete trial count")
    if extra_trials:
        parser.error("benchmark CSV is missing a configuration with additional trials")
    configurations = sorted(samples, key=lambda key: (ORDER.index(key[0]), key[1], key[2]))
    labels = {}
    colors, markers = {}, {}
    cpu_keys = [key for key in configurations if key[0] == "CPU/OpenMP"]
    for key in configurations:
        backend, workers, graph = key
        labels[key] = (f"CPU/OpenMP ({workers} thread{'s' if workers != 1 else ''})" if backend == "CPU/OpenMP" else
                       f"MPI ({workers} ranks)" if backend == "MPI" else
                       "CPU serial (1 core)" if backend == "CPU serial" else backend)
        if graph:
            labels[key] += " + graph"
        colors[key] = (plt.get_cmap("viridis")((cpu_keys.index(key)+1)/(len(cpu_keys)+1))
                       if len(cpu_keys) > 1 and backend == "CPU/OpenMP" else COLORS[backend])
        markers[key] = MARKERS[backend]
    figure, (timing_axis, speedup_axis) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    medians: dict[str, dict[int, float]] = {}
    for backend in configurations:
        resolutions = sorted(samples[backend])
        values = [median(samples[backend][resolution]) for resolution in resolutions]
        medians[backend] = dict(zip(resolutions, values))
        lower = [value - min(samples[backend][resolution])
                 for resolution, value in zip(resolutions, values)]
        upper = [max(samples[backend][resolution]) - value
                 for resolution, value in zip(resolutions, values)]
        timing_axis.errorbar(resolutions, values, yerr=[lower, upper], label=labels[backend],
                             color=colors[backend], marker=markers[backend], linewidth=2,
                             capsize=3)
    timing_axis.set(xscale="log", yscale="log", xlabel="Grid resolution, N (for N x N)",
                    ylabel="Time per ETD4 step (s)", title="Complete timestep time")
    timing_axis.grid(True, which="both", alpha=0.25)
    timing_axis.legend(frameon=False, fontsize=8.5)

    baseline = next((values for key, values in medians.items() if key[0] == "CPU serial"), {})
    for backend in configurations:
        resolutions = sorted(set(baseline) & set(medians[backend]))
        speedups = [baseline[n] / medians[backend][n] for n in resolutions]
        speedup_axis.plot(resolutions, speedups, label=labels[backend], color=colors[backend],
                          marker=markers[backend], linewidth=2)
    speedup_axis.axhline(1.0, color="0.45", linewidth=1, linestyle="--")
    speedup_axis.set(xscale="log", yscale="log", xlabel="Grid resolution, N (for N x N)",
                     ylabel="Speedup over one CPU core", title="Backend speedup")
    speedup_axis.grid(True, which="both", alpha=0.25)

    all_resolutions = sorted({n for values in samples.values() for n in values})
    for axis in (timing_axis, speedup_axis):
        axis.set_xscale("log", base=2)
        axis.set_xticks(all_resolutions, labels=[f"{n:,}" for n in all_resolutions])
        axis.xaxis.set_minor_locator(NullLocator())
    figure.suptitle(f"2D Navier--Stokes ETD4 benchmark\n{metadata['cpu_model']} · "
                    f"{metadata['gpu']}", fontsize=11)
    figure.tight_layout()
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("svg", "png"):
        output = args.output_prefix.with_suffix(f".{extension}")
        figure.savefig(output, dpi=180, bbox_inches="tight")
        if extension == "svg":
            output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines())+"\n")
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
