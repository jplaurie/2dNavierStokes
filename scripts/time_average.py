#!/usr/bin/env python3
"""Average instantaneous NS spectra/fluxes and assess scalar sampling uncertainty.

CSV histories are streamed frame by frame; spectral memory is O(number of bins).
Correlation estimates require equally spaced scalar observations. They are finite
record diagnostics, not a certification of stationarity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

QUANTITIES = {
    "spectra.csv": ("energy_spectrum", "enstrophy_spectrum"),
    "fluxes.csv": ("energy_flux", "enstrophy_flux"),
}


def numeric_rows(path, columns):
    """Read instantaneous columns only, tolerating repeated concatenated headers."""
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(columns) <= set(reader.fieldnames):
            raise ValueError(f"{path}: missing columns {columns}")
        for line, row in enumerate(reader, 2):
            if row.get("time") == "time" and row.get("frame") == "frame":
                continue
            try:
                values = {name: int(row[name]) if name == "frame" else float(row[name])
                          for name in columns}
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:{line}: invalid numeric row") from error
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{path}:{line}: non-finite values")
            if values["time"] < 0 or not 0 <= values["frame"] <= 2**64-1:
                raise ValueError(f"{path}:{line}: invalid time/frame")
            yield values


def frames(path, columns):
    previous_frame, previous_time, grid = -1, -1.0, None
    for frame, group in itertools.groupby(numeric_rows(path, ("time", "frame", "wavenumber", *columns)),
                                          key=lambda row: int(row["frame"])):
        rows = sorted(group, key=lambda row: row["wavenumber"])
        time = rows[0]["time"]
        current_grid = [row["wavenumber"] for row in rows]
        if frame <= previous_frame or time <= previous_time:
            raise ValueError(f"{path}: duplicate/overlapping frames or non-increasing times")
        if any(row["time"] != time for row in rows) or len(set(current_grid)) != len(rows):
            raise ValueError(f"{path}: inconsistent times or duplicate wavenumbers")
        if current_grid[0] < 0 or (grid is not None and current_grid != grid):
            raise ValueError(f"{path}: incomplete frame or different wavenumber grid")
        grid = current_grid
        previous_frame, previous_time = frame, time
        yield frame, time, grid, [[row[column] for column in columns] for row in rows]


def average_histories(directory, start_time=None, end_time=None, averaging="trapezoid"):
    if averaging not in ("trapezoid", "samples"):
        raise ValueError("averaging must be trapezoid or samples")
    if any(value is not None and (not math.isfinite(value) or value < 0)
           for value in (start_time, end_time)):
        raise ValueError("time bounds must be finite and nonnegative")
    if start_time is not None and end_time is not None and start_time > end_time:
        raise ValueError("start time exceeds end time")
    paths = [Path(directory) / name for name in QUANTITIES]
    streams = [frames(path, columns) for path, columns in zip(paths, QUANTITIES.values())]
    sums, previous, count, total_weight = None, None, 0, 0.0
    first = last = None
    selection_hash = hashlib.sha256()
    sentinel = object()
    for left, right in itertools.zip_longest(*streams, fillvalue=sentinel):
        if left is sentinel or right is sentinel or left[:3] != right[:3]:
            raise ValueError("spectra and fluxes have different frames, times or grids")
        frame, time, grid, spectra = left
        fluxes = right[3]
        if (start_time is not None and time < start_time) or (end_time is not None and time > end_time):
            continue
        values = [a + b for a, b in zip(spectra, fluxes)]
        if sums is None:
            sums = [[0.0] * 4 for _ in grid]
            first = (frame, time)
        selection_hash.update(f"{frame},{time:.17g}\n".encode())
        if averaging == "samples":
            for target, row in zip(sums, values):
                for i, value in enumerate(row):
                    target[i] += value
            total_weight += 1
        elif previous is not None:
            dt = time - last[1]
            for target, before, after in zip(sums, previous, values):
                for i, (a, b) in enumerate(zip(before, after)):
                    target[i] += 0.5 * dt * (a + b)
            total_weight += dt
        previous, last = values, (frame, time)
        count += 1
    if count == 0:
        raise ValueError("no frames in selected time range")
    if count == 1 and averaging == "trapezoid":
        means = previous
    else:
        means = [[value / total_weight for value in row] for row in sums]
    if not all(math.isfinite(value) for row in means for value in row):
        raise ValueError("averaging overflow")
    return {"wavenumber": grid, "means": means, "frames": count,
            "first_frame": first[0], "last_frame": last[0],
            "first_time": first[1], "last_time": last[1], "averaging": averaging,
            "selection_sha256": selection_hash.hexdigest()}


def estimate_series(times, values):
    """Initial-positive paired autocorrelations and nonoverlapping batch means."""
    n = len(values)
    mean = statistics.fmean(values)
    variance = statistics.variance(values) if n > 1 else None
    result = dict(samples=n, sample_mean=mean,
                  sample_standard_deviation=math.sqrt(variance) if variance is not None else None,
                  effective_sample_count_estimate=None, integrated_autocorrelation_time_estimate=None,
                  statistical_inefficiency_estimate=None,
                  standard_error_from_batch_means=None, drift_screen="insufficient_samples")
    if n < 2:
        return result
    spacing = (times[-1] - times[0]) / (n - 1)
    if spacing <= 0 or any(not math.isclose(b-a, spacing, rel_tol=1e-6, abs_tol=spacing*1e-9)
                           for a, b in zip(times, times[1:])):
        result["drift_screen"] = "irregular_sampling"
        return result
    # A short or constant record cannot establish an effective sample count.
    if n < 16 or variance == 0:
        return result
    deviations = [value - mean for value in values]
    denominator = sum(value*value for value in deviations)
    def correlation(lag):
        return sum(deviations[i]*deviations[i+lag] for i in range(n-lag)) / denominator
    tau = 1.0
    maximum_lag = min(n//4, 2000)
    truncated = True
    for lag in range(1, maximum_lag, 2):
        pair = correlation(lag) + correlation(lag+1)
        if pair <= 0:
            truncated = False
            break
        tau += 2*pair
    block_size = max(1, math.ceil(2*tau))
    blocks = [statistics.fmean(values[i:i+block_size])
              for i in range(0, n-block_size+1, block_size)]
    sem = math.sqrt(statistics.variance(blocks)/len(blocks)) if len(blocks) >= 4 else None
    half = n//2
    drift = statistics.fmean(values[half:]) - statistics.fmean(values[:half])
    result.update(effective_sample_count_estimate=n/tau, integrated_autocorrelation_time_estimate=0.5*tau*spacing,
                  statistical_inefficiency_estimate=tau,
                  block_size=block_size, block_count=len(blocks),
                  autocorrelation_truncated=truncated,
                  standard_error_from_batch_means=sem, late_minus_early_mean=drift,
                  drift_screen=("no_drift_detected" if abs(drift) <= 4*sem else "drift_detected")
                  if sem is not None else "insufficient_samples")
    return result


def scalar_statistics(path, start_time, end_time, averaging):
    columns = ("energy", "enstrophy", "energy_dissipation_drag", "energy_dissipation_viscosity",
               "enstrophy_dissipation_drag", "enstrophy_dissipation_viscosity")
    rows = []
    previous = (-1, -1.0)
    for row in numeric_rows(path, ("time", "frame", *columns)):
        if row["frame"] <= previous[0] or row["time"] <= previous[1]:
            raise ValueError("diagnostics contain overlapping frames or non-increasing times")
        previous = row["frame"], row["time"]
        if start_time <= row["time"] <= end_time:
            rows.append(row)
    if not rows:
        return {"status": "no_scalar_samples"}
    times = [row["time"] for row in rows]
    results = {}
    for column in columns:
        values = [row[column] for row in rows]
        estimate = estimate_series(times, values)
        if averaging == "trapezoid" and len(rows) > 1:
            estimate["selected_mean"] = sum(0.5*(b-a)*(x+y)
                for a,b,x,y in zip(times,times[1:],values,values[1:])) / (times[-1]-times[0])
        else:
            estimate["selected_mean"] = statistics.fmean(values)
        # Batch SEM describes the sample mean, not an unequal-time weighted mean.
        results[column] = estimate
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="directory containing solver CSVs")
    parser.add_argument("--start-time", type=float, help="inclusive burn-in cutoff")
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--averaging", choices=("trapezoid", "samples"), default="trapezoid")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = average_histories(args.input_dir, args.start_time, args.end_time, args.averaging)
        scalar = scalar_statistics(args.input_dir / "diagnostics.csv", result["first_time"],
                                   result["last_time"], args.averaging)
        # Refuse to overwrite source data or any prior analysis.
        args.output_dir.mkdir(parents=True, exist_ok=False)
        columns = [name for names in QUANTITIES.values() for name in names]
        with (args.output_dir / "averages.dat").open("w") as stream:
            stream.write("# wavenumber " + " ".join(columns) + "\n")
            for k, means in zip(result.pop("wavenumber"), result.pop("means")):
                stream.write(" ".join(f"{value:.17e}" for value in (k, *means)) + "\n")
        result.update(input_directory=str(args.input_dir.resolve()), scalar_statistics=scalar,
                      uncertainty_scope="Batch errors describe equally spaced scalar sample means. "
                      "No spectral error bars or stationarity certification are inferred.",
                      autocorrelation_reference="https://itl.nist.gov/div898/handbook/eda/section3/eda35c.htm")
        (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote averages.dat and summary.json to {args.output_dir}")


if __name__ == "__main__":
    main()
