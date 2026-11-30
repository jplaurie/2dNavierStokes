#!/usr/bin/env python3
"""Average instantaneous NS spectra/fluxes and assess scalar sampling uncertainty.

CSV histories are streamed frame by frame; spectral memory is O(number of bins).
Correlation estimates require equally spaced scalar observations. They are finite
record diagnostics, not a certification of stationarity.
"""
from __future__ import annotations

import argparse
from array import array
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


class ScaledSum:
    """Compensated weighted sum in units of the largest observed magnitude."""
    __slots__ = ("scale", "total", "correction")

    def __init__(self):
        self.scale = self.total = self.correction = 0.0

    def add(self, value, weight=1.0):
        magnitude = abs(value)
        if magnitude > self.scale:
            factor = self.scale/magnitude
            self.total *= factor
            self.correction *= factor
            self.scale = magnitude
        term = (value/self.scale)*weight if self.scale else 0.0
        updated = self.total + term
        if abs(self.total) >= abs(term):
            self.correction += (self.total-updated) + term
        else:
            self.correction += (term-updated) + self.total
        self.total = updated

    def mean(self, weight):
        return ((self.total+self.correction)/weight)*self.scale


def numeric_rows(path, columns):
    """Read instantaneous columns only, tolerating repeated concatenated headers."""
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(columns) <= set(reader.fieldnames):
            raise ValueError(f"{path}: missing columns {columns}")
        for line, row in enumerate(reader, 2):
            if row.get("time") == "time" and row.get("frame") == "frame":
                if any(row.get(name) != name for name in columns):
                    raise ValueError(f"{path}:{line}: inconsistent repeated CSV header")
                continue
            try:
                values = {name: int(row[name]) if name == "frame" else float(row[name])
                          for name in columns}
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}:{line}: invalid numeric row") from error
            if not 0 <= values["frame"] <= 2**64-1:
                raise ValueError(f"{path}:{line}: invalid frame")
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{path}:{line}: non-finite values")
            if values["time"] < 0:
                raise ValueError(f"{path}:{line}: invalid time")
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
            sums = [[ScaledSum() for _ in range(4)] for _ in grid]
            first = (frame, time)
        selection_hash.update(f"{frame},{time:.17g}\n".encode())
        if averaging == "samples":
            for target, row in zip(sums, values):
                for total, value in zip(target, row):
                    total.add(value)
            total_weight += 1
        elif previous is not None:
            dt = time-last[1]
            for target, before, after in zip(sums, previous, values):
                for total, a, b in zip(target, before, after):
                    total.add(a, 0.5*dt)
                    total.add(b, 0.5*dt)
            total_weight = time-first[1]
        previous, last = values, (frame, time)
        count += 1
    if count == 0:
        raise ValueError("no frames in selected time range")
    means = previous if count == 1 and averaging == "trapezoid" else [
        [total.mean(total_weight) for total in row] for row in sums]
    if not all(math.isfinite(value) for row in means for value in row):
        raise ValueError("averaging overflow")
    return {"wavenumber": grid, "means": means, "frames": count,
            "first_frame": first[0], "last_frame": last[0],
            "first_time": first[1], "last_time": last[1], "averaging": averaging,
            "selection_sha256": selection_hash.hexdigest()}


def estimate_series(times, values):
    """Initial-positive paired autocorrelations and nonoverlapping batch means."""
    n = len(values)
    if n == 0 or len(times) != n:
        raise ValueError("times and values must have equal nonzero lengths")
    scale = max(abs(value) for value in values)
    normalized_mean = statistics.fmean(value/scale for value in values) if scale else 0.0
    mean = normalized_mean*scale
    deviations = array("d", (value/scale-normalized_mean for value in values)) if scale else array("d", [0.0])*n
    denominator = math.fsum(value*value for value in deviations)
    sigma = math.sqrt(denominator/(n-1))*scale if n > 1 else None
    result = dict(samples=n, sample_mean=mean,
                  sample_standard_deviation=sigma if sigma is None or math.isfinite(sigma) else None,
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
    if n < 16 or denominator == 0:
        return result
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
    blocks = [statistics.fmean(deviations[i:i+block_size])
              for i in range(0, n-block_size+1, block_size)]
    sem = math.sqrt(statistics.variance(blocks)/len(blocks))*scale if len(blocks) >= 4 else None
    half = n//2
    normalized_drift = statistics.fmean(deviations[half:]) - statistics.fmean(deviations[:half])
    drift = normalized_drift*scale
    drift_screen = ("no_drift_detected" if abs(normalized_drift) <= 4*(sem/scale) else "drift_detected") if sem is not None else "insufficient_samples"
    result.update(effective_sample_count_estimate=n/tau, integrated_autocorrelation_time_estimate=0.5*tau*spacing,
                  statistical_inefficiency_estimate=tau,
                  block_size=block_size, block_count=len(blocks),
                  autocorrelation_truncated=truncated,
                  standard_error_from_batch_means=sem if sem is None or math.isfinite(sem) else None,
                  late_minus_early_mean=drift if math.isfinite(drift) else None,
                  drift_screen=drift_screen)
    return result


def scalar_statistics(path, start_time, end_time, averaging, expected_selection=None):
    columns = ("energy", "enstrophy", "energy_dissipation_drag", "energy_dissipation_viscosity",
               "enstrophy_dissipation_drag", "enstrophy_dissipation_viscosity")
    times = array("d")
    histories = {name: array("d") for name in columns}
    selection_hash = hashlib.sha256()
    previous = (-1, -1.0)
    for row in numeric_rows(path, ("time", "frame", *columns)):
        if row["frame"] <= previous[0] or row["time"] <= previous[1]:
            raise ValueError("diagnostics contain overlapping frames or non-increasing times")
        previous = row["frame"], row["time"]
        if start_time <= row["time"] <= end_time:
            times.append(row["time"])
            for name in columns:
                histories[name].append(row[name])
            selection_hash.update(f"{row['frame']},{row['time']:.17g}\n".encode())
    if expected_selection is not None and (len(times) != expected_selection["frames"] or
            selection_hash.hexdigest() != expected_selection["selection_sha256"]):
        raise ValueError("diagnostics and spectra/fluxes have different selected frames or times")
    if not times:
        return {"status": "no_scalar_samples"}
    results = {}
    for column, values in histories.items():
        estimate = estimate_series(times, values)
        if averaging == "trapezoid" and len(times) > 1:
            total = ScaledSum()
            for i in range(1, len(times)):
                weight = 0.5*(times[i]-times[i-1])
                total.add(values[i-1], weight)
                total.add(values[i], weight)
            estimate["selected_mean"] = total.mean(times[-1]-times[0])
        else:
            estimate["selected_mean"] = estimate["sample_mean"]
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
                                   result["last_time"], args.averaging, expected_selection=result)
        columns = [name for names in QUANTITIES.values() for name in names]
        grid, means = result.pop("wavenumber"), result.pop("means")
        result.update(input_directory=str(args.input_dir.resolve()), scalar_statistics=scalar,
                      uncertainty_scope="Batch errors describe equally spaced scalar sample means. "
                      "No spectral error bars or stationarity certification are inferred.",
                      autocorrelation_reference="https://itl.nist.gov/div898/handbook/eda/section3/eda35c.htm")
        # Validate JSON before creating outputs, including all scalar estimates.
        summary = json.dumps(result, indent=2, allow_nan=False)+"\n"
        args.output_dir.mkdir(parents=True, exist_ok=False)
        with (args.output_dir / "averages.dat").open("w") as stream:
            stream.write("# wavenumber " + " ".join(columns) + "\n")
            for k, row in zip(grid, means):
                stream.write(" ".join(f"{value:.17e}" for value in (k, *row)) + "\n")
        (args.output_dir / "summary.json").write_text(summary)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
    print(f"Wrote averages.dat and summary.json to {args.output_dir}")


if __name__ == "__main__":
    main()
