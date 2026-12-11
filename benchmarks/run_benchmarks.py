#!/usr/bin/env python3
"""Run calibrated CPU, MPI, and CUDA 2D Navier--Stokes benchmarks."""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from datetime import datetime, timezone
import json
import hashlib
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys


BACKENDS = {
    "serial": ("CPU serial", "ns2d_benchmark_cpu_serial"),
    "cpu": ("CPU/OpenMP", "ns2d_benchmark_cpu"),
    "mpi": ("MPI", "ns2d_benchmark_mpi"),
    "cuda": ("CUDA FP64", "ns2d_benchmark_cuda"),
    "cuda_mixed": ("CUDA mixed", "ns2d_benchmark_cuda_mixed"),
}


def checked_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@lru_cache(maxsize=1)
def cpu_topology() -> list[list[int]]:
    if not hasattr(os, "sched_getaffinity"):
        return []
    cores: dict[tuple[str, str], list[int]] = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = (topology / "physical_package_id").read_text().strip()
            core = (topology / "core_id").read_text().strip()
        except OSError:
            return []
        cores.setdefault((package, core), []).append(cpu)
    return list(cores.values())


def physical_core_count() -> int:
    return len(cpu_topology()) or (os.cpu_count() or 1)


def cpu_mask(threads: int) -> list[int]:
    cores = cpu_topology()
    if not cores or not shutil.which("taskset"):
        return []
    physical = [core[0] for core in cores]
    siblings = [cpu for core in cores for cpu in core[1:]]
    return (physical + siblings)[:threads]


def benchmark_environment(threads: int) -> dict[str, str]:
    environment = os.environ.copy()
    # OpenMP binding narrows the calling thread's mask before FFTW creates its
    # pthread workers. Keep the whole process mask available to both pools.
    environment.update({"OMP_NUM_THREADS": str(threads), "OMP_PROC_BIND": "FALSE",
                        "OMP_DYNAMIC": "FALSE"})
    environment.pop("OMP_PLACES", None)
    environment.pop("GOMP_CPU_AFFINITY", None)
    return environment


def parse_result(stdout: str) -> dict[str, str]:
    line = next((line for line in reversed(stdout.splitlines())
                 if line.startswith("BENCHMARK,")), "")
    fields = next(csv.reader([line]), [])
    if len(fields) != 7:
        raise RuntimeError(f"could not parse benchmark output:\n{stdout}")
    result = dict(zip(("record", "reported_backend", "nx", "ny", "steps", "seconds",
                     "seconds_per_step"), fields))
    checksum = next((line.split(",", 1)[1] for line in stdout.splitlines()
                     if line.startswith("CHECKSUM,")), None)
    if checksum is None or not math.isfinite(float(checksum)):
        raise RuntimeError("benchmark final-state checksum is missing or non-finite")
    result["checksum"] = checksum
    if any(not math.isfinite(float(result[key])) or float(result[key]) <= 0
           for key in ("seconds", "seconds_per_step", "steps")):
        raise RuntimeError("benchmark returned invalid timing")
    if not math.isclose(float(result["seconds_per_step"]) * int(result["steps"]),
                        float(result["seconds"]), rel_tol=1e-10):
        raise RuntimeError("inconsistent benchmark timing")
    return result


def command_for(backend: str, executable: Path, resolution: int, steps: int,
                warmup: int, mpi_ranks: int, cpu_threads: int, cuda_graph: bool = False, planning: str = "estimate") -> list[str]:
    threads = cpu_threads if backend == "cpu" else 1
    arguments = [str(executable), str(resolution), str(steps), str(warmup), str(threads),
                 str(int(cuda_graph)), planning]
    if backend == "mpi":
        return ["mpirun", "--bind-to", "core", "--map-by", "core", "-n",
                str(mpi_ranks), *arguments]
    if backend in ("cpu", "serial"):
        cpus = cpu_mask(threads)
        if cpus:
            return ["taskset", "--cpu-list", ",".join(map(str, cpus)), *arguments]
    return arguments


def run_once(backend: str, executable: Path, resolution: int, steps: int, warmup: int,
             mpi_ranks: int, cpu_threads: int, cuda_graph: bool = False,
             planning: str = "estimate") -> dict[str, str]:
    environment = benchmark_environment(cpu_threads if backend == "cpu" else 1)
    command = command_for(backend, executable, resolution, steps, warmup,
                          mpi_ranks, cpu_threads, cuda_graph, planning)
    completed = subprocess.run(command, text=True, capture_output=True, env=environment)
    if completed.returncode != 0:
        raise RuntimeError(
            f"benchmark failed ({' '.join(command)}):\n{completed.stdout}{completed.stderr}"
        )
    result = parse_result(completed.stdout)
    if (int(result["nx"]), int(result["ny"]), int(result["steps"])) != (resolution, resolution, steps):
        raise RuntimeError("benchmark returned a different grid or step count")
    return result


def calibrated_steps(backend: str, executable: Path, resolution: int, minimum_warmup: int,
                     mpi_ranks: int, cpu_threads: int, target_seconds: float,
                     minimum_timed_steps: int, warmup_seconds: float = 1.0,
                     cuda_graph: bool = False, planning: str = "estimate") -> tuple[int, int]:
    steps = 1
    while True:
        result = run_once(backend, executable, resolution, steps, minimum_warmup,
                          mpi_ranks, cpu_threads, cuda_graph, planning)
        seconds = float(result["seconds"])
        if seconds >= 0.1 or steps >= 1_000_000:
            break
        steps = min(1_000_000, steps * 4)
    seconds_per_step = seconds / steps
    return (max(minimum_timed_steps,
                min(1_000_000, math.ceil(target_seconds / seconds_per_step))),
            max(minimum_warmup, min(1_000_000, math.ceil(warmup_seconds / seconds_per_step))))


def metadata(repo: Path, args: argparse.Namespace) -> dict[str, object]:
    cpu_model = "unknown"
    try:
        match = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(),
                          re.MULTILINE)
        if match:
            cpu_model = match.group(1).strip()
    except OSError:
        pass
    thread_counts = set(args.cpu_thread_counts or [args.cpu_threads]) if "cpu" in args.backends else set()
    if "serial" in args.backends:
        thread_counts.add(1)
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "physical_cores_detected": physical_core_count(),
        "cpu_openmp_threads": args.cpu_threads,
        "openmp_proc_bind": False,
        "cpu_masks_by_thread_count": {count: cpu_mask(count) or None
                                      for count in sorted(thread_counts)},
        "mpi_ranks": args.mpi_ranks,
        "gpu": checked_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]),
        "gpu_driver": checked_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        "compiler": checked_output(["c++", "--version"]).splitlines()[0],
        "mpi": checked_output(["mpirun", "--version"]).splitlines()[0],
        "cuda_compiler": checked_output(["nvcc", "--version"]).splitlines()[-1],
        "git_commit": checked_output(["git", "-C", str(repo), "rev-parse", "HEAD"]),
        "git_dirty": checked_output(["git", "-C", str(repo), "status", "--porcelain"])
                     not in ("", "unknown"),
        "resolutions": args.resolutions,
        "trials": args.trials,
        "target_timed_seconds_per_trial": args.target_seconds,
        "minimum_timed_steps": args.minimum_timed_steps,
        "warmup_steps_minimum": args.warmup_steps,
        "target_warmup_seconds": args.warmup_seconds,
        "cpu_thread_counts": args.cpu_thread_counts,
        "cuda_graph_enabled": args.cuda_graph,
        "fftw_planning": args.fftw_planning,
        "working_diff_sha256": hashlib.sha256(subprocess.check_output(
            ["git", "-C", str(repo), "diff", "HEAD"])).hexdigest(),
        "status": "incomplete",
        "integrator": "ETD4-B",
        "dealiasing": "3/2 padding",
        "mixed_precision": "FP64 state/integration; FP32 padded FFTs and physical product",
        "timing_excludes": [
            "process and MPI startup", "CUDA context creation", "FFT planning",
            "allocation", "coefficient construction and upload", "state initialization/upload",
            "warm-up steps", "state download", "diagnostics", "file output",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build/bench"))
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.csv"))
    parser.add_argument("--metadata", type=Path, default=Path("benchmarks/system.json"))
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    parser.add_argument("--resolutions", nargs="+", type=int,
                        default=[64, 128, 256, 512, 1024, 2048, 4096])
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--target-seconds", type=float, default=1.0)
    parser.add_argument("--warmup-seconds", type=float, default=1.0)
    parser.add_argument("--cpu-thread-counts", nargs="+", type=int,
                        help="measure each OpenMP thread count separately")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--fftw-planning", choices=("estimate", "measure", "patient"), default="estimate")
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--minimum-timed-steps", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=physical_core_count())
    parser.add_argument("--mpi-ranks", type=int, default=physical_core_count())
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    positive = [*(args.cpu_thread_counts or []), *args.resolutions, args.trials, args.warmup_steps, args.minimum_timed_steps,
                args.cpu_threads, args.mpi_ranks]
    if any(value <= 0 for value in positive) or not math.isfinite(args.target_seconds) or args.target_seconds <= 0 or not math.isfinite(args.warmup_seconds) or args.warmup_seconds < 0:
        parser.error("resolutions, counts, and durations must be positive")
    for name, values in (("backends", args.backends), ("resolutions", args.resolutions),
                         ("CPU thread counts", args.cpu_thread_counts or [])):
        if len(values) != len(set(values)):
            parser.error(f"duplicate {name} would repeat timing trials")
    repo = Path(__file__).resolve().parents[1]
    build = (repo / args.build_dir).resolve() if not args.build_dir.is_absolute() else args.build_dir
    executables: dict[str, Path] = {}
    for backend in args.backends:
        executable = build / BACKENDS[backend][1]
        if not executable.is_file():
            parser.error(f"missing {executable}; build the benchmark targets first")
        if backend == "mpi" and not shutil.which("mpirun"):
            parser.error("mpirun is not available")
        executables[backend] = executable

    output = (repo / args.output).resolve() if not args.output.is_absolute() else args.output
    metadata_path = ((repo / args.metadata).resolve()
                     if not args.metadata.is_absolute() else args.metadata)
    if output == metadata_path:
        parser.error("CSV and metadata paths must differ")
    if (output.exists() or metadata_path.exists()) and not args.overwrite:
        parser.error(f"{output} exists; pass --overwrite to replace it")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    provenance = metadata(repo, args)
    provenance["executables"] = {key: {"path": str(value), "sha256": hashlib.sha256(value.read_bytes()).hexdigest()}
                                 for key, value in executables.items()}
    cache = build / "CMakeCache.txt"
    provenance["cmake_cache"] = cache.read_text() if cache.exists() else None
    provenance["source_hashes"] = {str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ("src", "benchmarks") for path in sorted((repo / directory).iterdir())
        if path.is_file() and path.suffix in (".cpp", ".hpp", ".cu", ".py")}
    metadata_path.write_text(json.dumps(provenance, indent=2) + "\n")

    columns = ["backend", "resolution", "grid_points", "trial", "steps", "warmup_steps",
               "seconds", "seconds_per_step", "grid_points_per_second",
               "cpu_threads", "mpi_ranks", "cuda_graph", "fftw_planning", "checksum"]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        configurations = [(backend, threads) for backend in args.backends
                          for threads in (args.cpu_thread_counts or [args.cpu_threads]
                                          if backend == "cpu" else [1])]
        for resolution in args.resolutions:
            calibrated = {}
            for backend, threads in configurations:
                calibrated[backend, threads] = calibrated_steps(
                    backend, executables[backend], resolution, args.warmup_steps,
                    args.mpi_ranks, threads, args.target_seconds,
                    args.minimum_timed_steps, args.warmup_seconds,
                    args.cuda_graph, args.fftw_planning)
            # Rotate configuration order between trials to reduce order bias.
            for trial in range(1, args.trials + 1):
                offset = (trial - 1) % len(configurations)
                for backend, threads in configurations[offset:] + configurations[:offset]:
                    steps, warmup = calibrated[backend, threads]
                    result = run_once(backend, executables[backend], resolution, steps, warmup,
                                      args.mpi_ranks, threads, args.cuda_graph, args.fftw_planning)
                    step_time = float(result["seconds_per_step"])
                    writer.writerow({
                        "backend": BACKENDS[backend][0], "resolution": resolution,
                        "grid_points": resolution * resolution, "trial": trial,
                        "steps": result["steps"], "warmup_steps": warmup,
                        "seconds": result["seconds"], "seconds_per_step": step_time,
                        "grid_points_per_second": resolution * resolution / step_time,
                        "cpu_threads": threads, "mpi_ranks": args.mpi_ranks if backend == "mpi" else 1,
                        "cuda_graph": int(args.cuda_graph and backend.startswith("cuda")),
                        "fftw_planning": args.fftw_planning, "checksum": result["checksum"],
                    })
                    stream.flush()
                    print(f"{BACKENDS[backend][0]} threads={threads} N={resolution} trial={trial}: "
                          f"{step_time:.6g} s/step ({warmup} warm-up steps)", flush=True)
    provenance["status"] = "complete"
    provenance["completed_utc"] = datetime.now(timezone.utc).isoformat()
    metadata_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"wrote {output}")
    print(f"wrote {metadata_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
