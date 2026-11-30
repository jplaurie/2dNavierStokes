# Backend benchmarks

Benchmark tooling for **v0.5.0**. The recorded campaigns retain their original
pre-release build labels and measured source hashes; the exact source snapshot
is linked below. Version metadata changes do not alter those measurements.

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
ranks, and `CPU serial` is linked to code compiled without OpenMP or threaded FFTW. The mixed CUDA
backend retains the spectral state, integrator stages, coefficients, forcing, and noise in FP64;
only the padded FFT fields and physical-space Jacobian product use FP32.

The plot's timing panel reports absolute ETD4 step time. Its speedup panel is normalized by the
single-core `CPU serial` backend, which is the conventional baseline for total parallel speedup.

Raw trials are stored in `results.csv`; exact machine, compiler, run settings, and timing exclusions
are in `system.json`. Override durations, resolutions, backends, CPU threads, or MPI ranks through
`run_benchmarks.py --help`. The runner uses only the Python standard library; plot generation also
requires Matplotlib.

## Reproducible campaigns

The runner now calibrates both timed work and warm-up duration, rotates backend
order between trials, checks positive/consistent timings and a finite final-state
checksum, and records executable SHA-256 hashes, source hashes and the CMake cache.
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
The default is `estimate`, matching the original benchmark and solver default.

As in the 1D solver, measure thread scaling rather than assuming every core helps:

```bash
python3 benchmarks/run_benchmarks.py --build-dir build/release \
  --backends serial cpu --cpu-thread-counts 1 2 4 8 12 \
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

The original v0.3 raw CSV and machine metadata are retained under
[`historical_v0.3/`](historical_v0.3/).


## Recorded campaign, 2026-11-30

- `results.csv` / `system.json`: all five backends, 64²–4096², CUDA graphs enabled.
- `thread_results.csv` / `thread_system.json`: serial CPU plus 1/2/4/8/12 OpenMP
  threads, 64²–2048². No samples from different thread counts are pooled.
- `cuda_launch_results.csv` / `cuda_launch_system.json`: FP64 and mixed CUDA,
  64²–4096², graphs disabled, with all other benchmark settings retained.

All three campaigns use three trials per configuration, a one-second timing
and warm-up target, at least three measured steps and at least two warm-up steps.
Both CUDA variants passed backend regression and sampled-statistics tests with
and without graph replay. Release validation covered 23 tests across the CPU,
MPI and CUDA builds; a minimal build without OpenMP/HDF5/MPI/CUDA passed 10 tests.
Test results validate the exercised cases rather than certifying arbitrary
production parameters or long-time mixed-precision accuracy.


The runner rejects repeated backend, resolution and thread-count selections,
which would otherwise duplicate trial numbers and bias pooled results. The
plotter rejects duplicate trials, incomplete trial counts and missing resolutions.
Calibration probes are capped at one million steps as well as the timed and
warm-up work. The measured CSVs remain the original, complete campaigns;
second-pass changes affect input validation, plotting and restart/analysis
handling rather than the timed integration kernels.

The source snapshot used for the recorded campaigns is preserved in
[73989941dd9a](https://github.com/jplaurie/2dNavierStokes/commit/73989941dd9ade7bb1719ed6258a577cdd91b3bd).
Its source files match the per-file SHA-256 hashes in all three metadata files.
