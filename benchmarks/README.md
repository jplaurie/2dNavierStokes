# Backend benchmarks

The current CPU/OpenMP series uses `fftw3_omp`. The serial CPU, single-threaded MPI
rank, and CUDA trials retain their original settings. The original measurements and the
OpenMP refresh are identified separately in the JSON metadata.

This benchmark times complete unforced ETD4-B timesteps on square grids with 3/2-rule padding. Each step
contains four nonlinear right-hand-side evaluations; each evaluation performs four inverse FFTs,
one physical-space Jacobian product, and one forward FFT.

The timed interval starts after construction, FFT planning, allocation, coefficient/state upload,
and warm-up. Synchronization is included at both timing boundaries. Diagnostics, output, and the
final GPU download are excluded.

Build and run all backends, then create the README plot:

```bash
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release
cmake --build build/bench --parallel
python3 benchmarks/run_benchmarks.py --overwrite
python3 benchmarks/plot_benchmarks.py
```

By default, CPU/OpenMP and MPI use one worker per detected physical core. MPI uses single-threaded
ranks, and `CPU serial` is linked to code compiled without OpenMP or threaded FFTW. On Linux,
the runner uses `taskset` when available to assign one logical CPU per physical core before using
SMT siblings. The process CPU mask applies to both the solver’s OpenMP loops and the FFTs. The mixed CUDA backend retains the spectral state, integrator stages, coefficients, forcing, and noise in FP64;
only the padded FFT fields and physical-space Jacobian product use FP32.

Each benchmark links the same compiled backend as
its corresponding solver. A full CUDA build compiles the backend once for FP64
and once for mixed precision. To check a new build against the CPU reference
before timing it, follow the [MPI and CUDA test instructions](../README.md#build-and-test).

The plot's timing panel reports absolute ETD4 step time. Its speedup panel is normalized by the
single-core `CPU serial` backend, which is the conventional baseline for total parallel speedup.

Raw trials are stored in `results.csv`; exact machine, compiler, run settings, and timing exclusions
are in `system.json`. Override durations, resolutions, backends, CPU threads, or MPI ranks through
`run_benchmarks.py --help`. The runner uses only the Python standard library; plot generation also
requires Matplotlib.

## Reproducible campaigns

The runner calibrates both timed work and warm-up duration, rotates backend
order between trials, checks positive/consistent timings and a finite final-state
checksum, and records executable SHA-256 hashes, source hashes and the CMake cache.
The runner rejects repeated backend, resolution, or thread-count selections.
The plotter checks for duplicate trials, missing trials, and missing resolutions.
Metadata remains `status: incomplete` until all requested trials complete; the
plotter refuses an incomplete campaign. Calibration targets are estimates, not
strict wall-clock limits. The warm-up and timed-step counts are capped at one
million, with the configured minimums retained. A finite checksum is a health
check, not a backend-accuracy comparison: different calibrated durations advance
different numbers of steps. Use the regression suite to compare numerical results.

Run the current backend comparison with graph replay enabled on CUDA:

```bash
python3 benchmarks/run_benchmarks.py --build-dir build/release \
  --resolutions 64 128 256 512 1024 2048 4096 \
  --trials 3 --target-seconds 1 --warmup-seconds 1 --cuda-graph --overwrite
python3 benchmarks/plot_benchmarks.py
```

The `--cuda-graph` flag affects CUDA executables only. Without it the runner
measures ordinary CUDA launches. `--fftw-planning estimate|measure|patient`
selects host FFT planning explicitly; planning remains outside the timed region.
The benchmark defaults to `estimate`. The solver defaults to `measure`.

Measure CPU thread scaling with a separate campaign.

```bash
python3 benchmarks/run_benchmarks.py --build-dir build/release \
  --backends serial cpu --cpu-thread-counts 1 2 4 6 8 12 24 \
  --resolutions 64 128 256 512 1024 2048 \
  --output benchmarks/thread_results.csv --metadata benchmarks/thread_system.json
python3 benchmarks/plot_benchmarks.py --input benchmarks/thread_results.csv \
  --metadata benchmarks/thread_system.json --output-prefix benchmarks/thread_scaling
```

Thread configurations remain separate series in the plot. Medians and observed
minimum/maximum trial ranges are displayed; these ranges are not confidence
intervals. CPU speedups use the independently compiled serial executable.

For a separate graph-disabled comparison, use `--backends cuda cuda_mixed`,
omit `--cuda-graph`, and choose distinct output/metadata files. Do not pool graph
modes, thread counts or FFT planning modes into one set of timing trials. A plot
without a serial baseline has no speedup curves.

## Recorded campaign, 2026-12-11

- `results.csv` / `system.json`: all five backends, 64²–4096², CUDA graphs enabled.
- `thread_results.csv` / `thread_system.json`: serial CPU plus 1/2/4/8/12 OpenMP
  threads, 64²–2048². No samples from different thread counts are pooled.
- `cuda_launch_results.csv` / `cuda_launch_system.json`: FP64 and mixed CUDA,
  64²–4096², graphs disabled, with all other benchmark settings retained.

The regular sweeps use three trials per configuration, a one-second timing
and warm-up target, at least three measured steps and at least two warm-up steps.
The three JSON files record executable hashes, source hashes, process CPU masks,
and sampled host activity. The Release build used CUDA architecture 120
(`-DNS2D_CUDA_ARCHITECTURES=120`) for the RTX 5070. To check a build on your own hardware,
use the [backend regression tests](../README.md#build-and-test).

### 128 × 128 OpenMP follow-up

The backend comparison and the CPU sweep each include six additional 12-thread trials at
128 × 128. Each follow-up used the refreshed OpenMP-linked executable, physical-core mask,
FFTW planning mode, and calibration targets. The appended CSV rows use trial IDs 4 through 9 for that
point. The plot uses all nine trials for its median and observed range. All other points
retain their original trials.

To repeat this measurement after building the Release benchmark executable:

```bash
python3 benchmarks/run_benchmarks.py --build-dir build/release \
  --backends cpu --resolutions 128 --cpu-threads 12 --trials 6 \
  --output /tmp/ns2d-128-followup.csv --metadata /tmp/ns2d-128-followup.json
```

The eight-thread configuration at 256 × 256 was recalibrated because its initial
timed intervals fell well below the target duration. The CSV contains the repeated
trials, and `calibration_repeats` in the OpenMP refresh metadata records both settings.

The 6-thread and 24-thread series were added to the recorded CPU sweep using the same
OpenMP-linked executable and planning mode. Their run metadata is in
`thread_sweep_extension` in `thread_system.json`.
