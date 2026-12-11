# 2D Navier–Stokes pseudo-spectral solver

A C++20 solver for the doubly periodic two-dimensional vorticity equation. It
uses a dealiased pseudo-spectral method, supports deterministic and stochastic
forcing, and writes restartable simulations with CSV diagnostics.

Solver version `0.5.0` supports independent diagnostic sampling and running
averages across restarts. Saved diagnostics can also be averaged over a chosen
time window. See [diagnostic sampling](#diagnostic-sampling-and-running-averages)
and the [analysis guide](scripts/README.md#statistical-averages-and-burn-in).

Five executables share the same model, parameter format, integration methods,
and output format:

| Executable | Backend | Use case |
| --- | --- | --- |
| `navier_stokes_cpu_serial` | Serial FFTW | Single-core reference and benchmarking |
| `navier_stokes_cpu` | FFTW, with optional OpenMP | Standard shared-memory runs |
| `navier_stokes_mpi` | FFTW-MPI, with optional OpenMP | Distributed-memory runs |
| `navier_stokes_cuda` | FP64 CUDA and cuFFT | Full-double NVIDIA GPU runs |
| `navier_stokes_cuda_mixed` | FP64 state/integration, FP32 FFT path | Faster NVIDIA GPU runs when mixed precision is acceptable |

When HDF5 is available, `ns2d_hdf5_export` converts compressed vorticity
snapshots back to solver text fields or directly plottable gnuplot tables.

## Equation, forcing, and dissipation

The solver evolves the scalar vorticity $\omega(\boldsymbol{x},t)$ on the
doubly periodic domain $L_x=2\pi A_r$, $L_y=2\pi$, where $A_r$ is
`aspectRatio`. The complete equation represented by the parameter file is

```math
\partial_t\omega
+\boldsymbol{u}\cdot\nabla\omega
+\beta\,\partial_x\psi
=-\nu(-\Delta)^p\omega
-\alpha(-\Delta)^q\omega
+F(\boldsymbol{x},t),
```

with the streamfunction and incompressible velocity defined by

```math
\omega=\Delta\psi,
\qquad
\boldsymbol{u}=(-\partial_y\psi,\,\partial_x\psi),
\qquad
\nabla\cdot\boldsymbol{u}=0.
```

The beta-plane term is present only when `betaPlane true`; its coefficient is
`beta`. In Fourier space, the linear part is

```math
\partial_t\widehat\omega_{\boldsymbol{k}}\big|_{\mathrm{linear}}
=\left[
  i\beta\frac{k_x}{|\boldsymbol{k}|^2}
  -\nu|\boldsymbol{k}|^{2p}
  -\alpha|\boldsymbol{k}|^{2q}
 \right]\widehat\omega_{\boldsymbol{k}},
\qquad \boldsymbol{k}\ne\boldsymbol{0}.
```

Here $(\nu,p)$ are `viscosity` and `viscosityOrder`, and
$(\alpha,q)$ are `linearDrag` and `dragOrder`. Thus the same implementation
covers ordinary or hyperviscosity through $p$, and linear or scale-selective
drag through $q$. The zero vorticity mode is removed.

With $F=\nu=\alpha=0$, nonlinear advection and the beta-plane term conserve
kinetic energy and enstrophy:

```math
E=\frac12\int_\Omega|\boldsymbol{u}|^2\,d^2x
=\frac12\sum_{\boldsymbol{k}\ne0}
  \frac{|\widehat\omega_{\boldsymbol{k}}|^2}{|\boldsymbol{k}|^2},
\qquad
Z=\frac12\int_\Omega\omega^2\,d^2x
=\frac12\sum_{\boldsymbol{k}}|\widehat\omega_{\boldsymbol{k}}|^2,
```

up to the Fourier-normalization/domain-area convention used by the diagnostic
files.

### Forcing profiles

For `annulus` and `exponential`, the forcing is real-valued Gaussian
white-in-time noise. In spectral notation,

```math
d\widehat\omega_{\boldsymbol{k}}\big|_{\mathrm{force}}
=f(|\boldsymbol{k}|)\,dW_{\boldsymbol{k}},
\qquad
\mathbb{E}[dW_{\boldsymbol{k}}]=0,
\qquad
\mathbb{E}[dW_{\boldsymbol{k}}dW_{\boldsymbol{k}'}^*]
=\delta_{\boldsymbol{k}\boldsymbol{k}'}\,dt,
\qquad
dW_{-\boldsymbol{k}}=dW_{\boldsymbol{k}}^*,
```

with envelopes

```math
\begin{aligned}
f_{\mathrm{annulus}}(k)
  &=A\,\mathbf{1}_{\{\lvert k-k_f\rvert<\Delta k\}},\\
f_{\mathrm{exponential}}(k)
  &=A\left(\frac{k}{k_f}\right)^s
    \exp\!\left[-\left(\frac{k}{k_f}\right)^s\right].
\end{aligned}
```

The symbols $A,k_f,\Delta k,s$ map to `forcingAmplitude`,
`forcingWavenumber`, `forcingWidth`, and `forcingShapeOrder`. A positive
`targetEnergyInjectionRate` rescales the stochastic spectrum to the requested
coefficient

```math
\varepsilon=\frac12\sum_{\boldsymbol{k}\ne0}
\frac{|f(|\boldsymbol{k}|)|^2}{|\boldsymbol{k}|^2},
```

using the solver's real-transform multiplicities. `singleMode` is
deterministic and acts on the two independent stored modes corresponding to
$(m,m)$ and $(m,-m)$, with signs chosen to preserve a real vorticity
field and $m=\texttt{forcingWavenumber}$.

### Parameter-symbol map and discretization

| Symbol | Parameter key | Meaning |
| --- | --- | --- |
| $N_x,N_y$ | `nx`, `ny` | Physical-grid dimensions |
| $A_r$ | `aspectRatio` | Domain aspect ratio $L_x/L_y$ |
| $\Delta t$ | `timeStep` | Fixed timestep |
| $\beta$ | `beta` | Beta-plane coefficient; gated by `betaPlane` |
| $\nu,p$ | `viscosity`, `viscosityOrder` | Small-scale damping coefficient and power |
| $\alpha,q$ | `linearDrag`, `dragOrder` | Large-scale damping coefficient and power |

Advection is evaluated on a fully padded 3/2-rule grid. The zero mode and the
even-grid Nyquist lines are removed. Available fixed-step integrators are
ETDRK2 (`etd2`), ETDRK3 (`etd3`), ETDRK4-B (`etd4`), and second-order
integrating-factor Runge–Kutta (`rk2`). Linear damping and beta-plane
propagation are integrated analytically.

## Requirements

The CPU build requires:

- CMake 3.20+
- a C++20 compiler
- FFTW3 development headers and library

OpenMP and FFTW's threads library are optional. Python 3 enables the complete
regression suite. MPI runs also need MPI and FFTW-MPI; CUDA runs need the NVIDIA
CUDA Toolkit and cuFFT, plus an NVIDIA GPU at run time. HDF5 is optional and
enables compressed field snapshots, HDF5 initial conditions, and the exporter.

On Arch Linux, the relevant packages are typically `fftw`, `hdf5`, `openmpi`,
`fftw-openmpi`, and `cuda`.

## Build and test

Start with the portable CPU build:

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release \
  -DNS2D_MPI=OFF -DNS2D_CUDA=OFF
cmake --build build/cpu -j
ctest --test-dir build/cpu --output-on-failure
```

To build every backend supported by the local toolchain, leave the optional
backends enabled:

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j
ctest --test-dir build/release --output-on-failure
```

CMake omits the MPI executable when MPI or FFTW-MPI is unavailable, and omits
the CUDA executables when no CUDA compiler is found. Useful options are:

```text
-DNS2D_OPENMP=OFF
-DNS2D_MPI=OFF
-DNS2D_CUDA=OFF
-DNS2D_HDF5=OFF
-DNS2D_CUDA_ARCHITECTURES=<CUDA architecture>
-DNS2D_BACKEND_TESTS=ON
```

For a local GPU build with CMake 3.24 or newer, set the architecture to
`native`. Make the intended GPUs visible while configuring and building.
The setting applies to both CUDA precisions.

```bash
cmake -S . -B build/cuda-native -DCMAKE_BUILD_TYPE=Release \
  -DNS2D_CUDA_ARCHITECTURES=native
cmake --build build/cuda-native --parallel --target navier_stokes_cuda navier_stokes_cuda_mixed
```

For a binary shared across machines, pass a quoted list of the target compute
capabilities. For example, `'-DNS2D_CUDA_ARCHITECTURES=86;120'` targets GPUs
with compute capabilities 8.6 and 12.0 using a toolkit that supports both.
Explicit targets also work on build hosts without a GPU. Leaving the option
empty uses CMake's CUDA architecture setting, which defaults to the compiler's
choice for NVCC. [CMake CUDA architectures](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html)

The standard suite covers numerical kernels, parameter handling, output, and
restart recovery. With HDF5 enabled it also tests interrupted writes using a
dedicated fault-injection executable. Recovery and successful writes exercise
the production solver.

On a workstation with MPI and a CUDA GPU, enable the optional backend tests.
The MPI checks launch two local ranks. The CUDA checks exercise FP64 and mixed
precision, including diagnostic sampling with and without graph replay. Both
backends are checked against direct Fourier convolution and CPU trajectories.

```bash
cmake -S . -B build/backends -DCMAKE_BUILD_TYPE=Release -DNS2D_BACKEND_TESTS=ON
cmake --build build/backends --parallel
ctest --test-dir build/backends -R mpi --no-tests=error --output-on-failure
ctest --test-dir build/backends -R cuda --no-tests=error --output-on-failure
```

Convenience targets are `make cpu`,
`make cpu-serial`, `make mpi`, `make cuda`, `make cuda-mixed`,
`make hdf5-export`, `make benchmark-backends`, and `make test`; set `BUILD_DIR`
if needed. CPU validation also runs on every push and pull request through the
GitHub Actions workflow.

## Performance benchmark

The measurements were made on 2026-12-11 on an AMD Ryzen 9 9900X and NVIDIA GeForce
RTX 5070. They time complete **unforced ETD4-B steps**, with 3/2-rule padding, one serial
CPU core, 12 OpenMP threads, 12 single-threaded MPI ranks, or one GPU. CUDA graph replay
is enabled in the backend comparison. Host FFT planning uses `estimate`.

![Current backend timestep time and speedup](benchmarks/backend_scaling.svg)

Median time per timestep in **milliseconds**, from three calibrated trials.

| Grid | CPU serial | OpenMP (12 threads) | MPI (12 ranks) | CUDA FP64 + graph | CUDA mixed + graph |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 512 | 28.612 | 28.895 | 11.771 | 3.858 | 0.509 |
| 1,024 × 1,024 | 160.342 | 127.969 | 71.554 | 14.776 | 2.522 |
| 2,048 × 2,048 | 772.575 | 296.541 | 452.675 | 65.019 | 12.364 |
| 4,096 × 4,096 | 4657.913 | 1148.661 | 3319.881 | 281.915 | 71.477 |

At 4,096 × 4,096, mixed CUDA took 71.48 ms per step, a 65.2× speedup
over serial CPU on this machine.

Each trial targets one second of timed work and one second of warm-up, with at least three
measured and two warm-up steps. The largest CPU cases therefore run longer. Planning,
initialization, warm-up, final-state download and checksum, diagnostics, and file output
are outside the timed interval. Synchronization is included at both boundaries. Error bars
show the observed minimum and maximum. The plots use three trials per point, with six
additional trials per plot for the 12-thread OpenMP point at 128 × 128.

The CPU thread sweep uses one hardware thread per physical core. The full assigned CPU mask
is available to both the OpenMP and FFTW pthread workers.

![CPU thread scaling](benchmarks/thread_scaling.svg)

| Grid | Lowest-median OpenMP thread count | Time per step (ms) |
| ---: | ---: | ---: |
| 64 × 64 | 4 | 0.350 |
| 128 × 128 | 1 | 1.711 |
| 256 × 256 | 4 | 4.825 |
| 512 × 512 | 4 | 23.026 |
| 1,024 × 1,024 | 4 | 105.956 |
| 2,048 × 2,048 | 12 | 305.301 |

At 128 × 128, the eight-thread sweep ranged from 2.37 to 19.09 ms per step. The 12-thread
slowdown recurred in a follow-up using the same executable and CPU mask. Eleven of the
twelve new trials took 18.55–25.10 ms, and one took 3.41 ms. With the original trials
included, the 12-thread median is 22.64 ms in the backend comparison and 21.39 ms in
the thread sweep. Their full ranges are 17.08–25.10 ms and 3.41–24.80 ms, respectively.

The mixed CUDA path retains state and integration in FP64 and uses FP32 for padded FFT fields
and the physical Jacobian product. At 2,048 × 2,048, the ratio of ordinary-launch time to
graph-replay time was 1.00× in FP64 and 1.00× in mixed precision. These ratios use
medians from separate campaigns.

Host activity was sampled about every two seconds in the original campaigns with the desktop
session active. No other GPU compute processes were observed. Peak sampled background CPU
use was equivalent to 0.54 logical CPUs. Raw measurements, executable and source hashes,
CMake configuration, and reproduction commands are in the [benchmark guide](benchmarks/README.md).

## Quick start

[`examples/quickstart.params`](examples/quickstart.params) is a small,
repeatable run. From the repository root, run:

```bash
./build/cpu/navier_stokes_cpu examples/quickstart.params
```

It writes snapshots and checkpoints to `data/quickstart_modern/`, and CSV
diagnostics to `output/quickstart_modern/`. Remove those directories or change
the paths before rerunning a fresh quick-start case.

The root [`params.txt`](params.txt) is a production-scale example. Copy it and
adjust the grid, time step, output directories, and run length before use; its
default step count is intentionally very large.

All executables take an optional parameter-file path. Without one, they read
`params.txt` in the current directory:

```bash
./build/release/navier_stokes_cpu run.params

OMP_NUM_THREADS=4 \
  mpirun -n 2 ./build/release/navier_stokes_mpi run.params

./build/release/navier_stokes_cuda run.params

./build/release/navier_stokes_cuda_mixed run.params
```

Set `threadCount` in the parameter file to select host OpenMP threads per
process; `0` uses the OpenMP runtime default. CPU and MPI FFTs use the same
count when FFTW threads support is available. For MPI, plan for
`ranks × threadCount` CPU cores. Spectral state, ETD coefficients, and stage
fields remain slab-distributed during timestepping. The backend gathers the
fields needed for diagnostics to rank zero at sampling and output steps.
Rank zero writes the simulation output.

Stochastic increments are generated once on rank zero in the same mode order as
the CPU reference, then scattered to the ranks that own those modes. Full-grid
forcing and noise-scale buffers used during setup are released before stepping;
only compact forced-mode data and local increments remain.

CUDA keeps state, ETD stages, nonlinear transforms, and forcing on the device.
Set `cudaGraphEnabled true` to capture and replay the fixed timestep as a CUDA
graph. This can reduce launch overhead in long production runs; leave it off
when inspecting individual kernels or compare both settings on representative
grids because large FFTs may dominate the timestep.

## Parameter files

Each nonempty line is `key value` or `key = value`; `#` begins a comment.
Keys are case-sensitive. Invalid keys, values, or extra fields stop the run.
Paths are interpreted relative to the directory from which the executable is
launched.

| Key | Purpose |
| --- | --- |
| `nx`, `ny` | Physical-grid dimensions. Both must be multiples of four and at least four. |
| `aspectRatio` | Positive `Lx / (2*pi)` domain aspect ratio. |
| `timeStep` | Positive fixed time step. |
| `numberOfSteps` | Additional steps to perform in this invocation. |
| `diagnosticSampleIntervalSteps` | Independent averaging cadence; `0` samples output events |
| `outputIntervalSteps` | Save every this many steps; the final step is always saved. |
| `integrator` | One of `etd2`, `etd3`, `etd4`, or `rk2`. |
| `betaPlane`, `beta` | Enable and set the beta-plane coefficient. |
| `viscosity`, `viscosityOrder` | Viscosity coefficient and spectral power. |
| `linearDrag`, `dragOrder` | Drag coefficient and spectral power. |
| `forcingEnabled` | Enable or disable forcing. |
| `forcingProfile` | `annulus`, `exponential`, or `singleMode`. |
| `forcingWavenumber` | Central physical wavenumber, or integer mode index for `singleMode`. |
| `forcingWidth` | Half-width of `annulus` forcing. |
| `forcingAmplitude` | Forcing amplitude before stochastic normalization. |
| `forcingShapeOrder` | Positive exponent for `exponential` forcing. |
| `targetEnergyInjectionRate` | Positive value normalizes stochastic forcing; `0` leaves its amplitude unchanged. |
| `randomSeed` | Reproducible 64-bit seed; `0` chooses and records a time-based seed. |
| `writeModeDiagnostics` | Write selected Fourier modes to `modes.csv`. |
| `fieldOutputFormat` | Physical snapshots: `text`, `hdf5`, or `both`. |
| `hdf5CompressionLevel` | Deflate level from `0` (off) through `9`. |
| `fftwPlanning` | FFTW planner: `estimate`, `measure`, or `patient`. |
| `fftwWisdomFile` | Optional FFTW wisdom file to import and update. |
| `cudaGraphEnabled` | Capture/replay the CUDA timestep on CUDA backends. |
| `threadCount` | Host threads per process; `0` uses the OpenMP default. |
| `overwriteOutput` | Allow replacement of an existing frame. It does not disable automatic restart. |
| `initialConditionFile` | Optional text or HDF5 vorticity snapshot. |
| `dataDirectory` | Snapshots, checkpoints, and restart metadata. |
| `outputDirectory` | CSV diagnostics and resolved run configuration. |

Booleans accept `true`/`false` or `1`/`0`. The solver writes the validated
configuration, selected backend, and actual random seed to
`outputDirectory/resolved_parameters.txt`.

`measure` and `patient` spend more time constructing FFT plans but can improve
repeated-transform performance. `fftwWisdomFile` persists those plans; MPI
broadcasts imported wisdom and gathers updated wisdom before rank zero saves it.

`annulus` and `exponential` are Gaussian white-in-time spectral forcing. A
positive `targetEnergyInjectionRate` normalizes their amplitude. `singleMode`
is deterministic forcing at the `(m, +m)` and `(m, -m)` modes, where `m` is
`forcingWavenumber`; it does not accept `targetEnergyInjectionRate`.

## Diagnostic sampling and running averages

To sample diagnostics every 100 steps and save fields every 1,000 steps, set

```text
outputIntervalSteps 1000
diagnosticSampleIntervalSteps 100
```

A positive sampling interval samples the initial state and every configured
number of completed steps. Only these scheduled samples enter the
`energy_spectrum_average`, `enstrophy_spectrum_average`, `energy_flux_average`
and `enstrophy_flux_average` columns. Intermediate output events and an
unscheduled final step do not add samples. Sampling does not write extra fields,
CSV rows or checkpoints. Each scheduled sample has equal weight; this is a
fixed-step sample mean. These cumulative columns include the initial transient;
there is no online burn-in/reset parameter. Measurements require an extra nonlinear evaluation and,
on accelerator/distributed runs, a state download/gather, so benchmark the cadence
for your workload.

With the default interval of `0`, each output event contributes one sample.
The two sets of mean columns use the following accumulators. Both store
per-shell sums and a count in a `DiagnosticSums` object.

| CSV columns in `spectra.csv` and `fluxes.csv` | C++ accumulator | Samples included |
| --- | --- | --- |
| `*_average` | `RestartState::sampledSums` | Scheduled diagnostic samples across all invocations of the run. |
| `segment_mean_*` | `segmentOutputSums` in `Solver::run` | Output events in the current invocation, including its final step. |

Restart metadata version 4 stores full-precision sums, sample count and completed
step count. A positive sampling interval retains its phase even when a run ends
between samples. Changing the interval, timestep or physical settings retains existing sums; the
combined mean then mixes sampling densities. Use a new run for a uniform window,
or recompute a chosen time window offline. The restored averaging window's start
time is recorded in `restart_state.txt` as `averagingStartTime`.

For burn-in selection, averages weighted by actual saved times, and scalar
correlation/error estimates, run:

```bash
python3 scripts/time_average.py --input-dir output/my_run \
  --start-time 10 --end-time 100 --output-dir analysis/my_run_t10_100
```

The output directory must be new. `averages.dat` contains the selected spectra
and flux means; `summary.json` contains the actual selected time/frame range,
scalar means, effective sample-count estimates and batch-means standard errors
when the record supports them. The default is trapezoidal time weighting;
`--averaging samples` selects equal snapshot weights.

Offline analysis uses **saved instantaneous CSV rows**, not the extra in-memory
samples used by the online running averages. Choose an adequate output cadence
for time-window analysis and uncertainty estimates. All three CSV streams must
have matching selected frame numbers and times. Short or irregular records
receive no correlation-based standard error; a passing drift screen does not
prove stationarity. Quantities retain the solver's spatial-average normalization.
See the [statistical-analysis guide](scripts/README.md#statistical-averages-and-burn-in)
for the full interpretation and examples.

## Output and restart

Each fresh run saves frame zero, then saves at the requested cadence and at the
final step. The initial frame has no diagnostics row because diagnostics are
written after an integration step. With a positive sampling interval, frame zero
contributes to the running mean.

CSV energy, enstrophy, dissipation rates, spectra, and fluxes use spatial-average
normalization. Multiply by `Lx * Ly` to obtain domain integrals. The diagnostics
notebook does this when `INTEGRATE_OVER_AREA=True`.

| Location | Contents |
| --- | --- |
| `dataDirectory/vorticity_NNNNNNNN.dat` | Whitespace-delimited physical vorticity matrix (`ny` rows by `nx` columns). |
| `dataDirectory/vorticity_NNNNNNNN.h5` | Optional physical `[ny,nx]` double dataset with grid/time metadata. |
| `dataDirectory/checkpoint_NNNNNNNN.bin` | Binary normalized spectral state for exact restart on compatible machines. |
| `dataDirectory/restart_state.txt` | Committed time and frame, grid identity, random-generator state, completed steps, and diagnostic sums and count. |
| `outputDirectory/diagnostics.csv` | Time, frame, energy, enstrophy, and damping rates. |
| `outputDirectory/spectra.csv` | Energy and enstrophy spectra by radial shell. |
| `outputDirectory/fluxes.csv` | Energy and enstrophy fluxes by radial shell. |
| `outputDirectory/modes.csv` | Optional selected complex Fourier modes. |
| `outputDirectory/forcing_summary.csv` | Forcing type, forced-mode count, and injection coefficients. |
| `outputDirectory/forcing_spectrum.csv` | Spectral forcing amplitude for each stored mode. |
| `outputDirectory/segments/` | Per-invocation parameter and forcing records. |

HDF5 snapshots are written atomically as one file per output frame. For
production runs, `fieldOutputFormat hdf5` avoids larger text snapshots; `both`
is useful while validating an analysis workflow. Convert a frame back to a
solver-compatible matrix or a gnuplot table with:

```bash
./build/release/ns2d_hdf5_export vorticity_00000010.h5 frame.dat
./build/release/ns2d_hdf5_export vorticity_00000010.h5 frame.gnuplot \
  --format gnuplot
```

The gnuplot columns are `x y vorticity`. HDF5 snapshots can also be passed
directly as `initialConditionFile` when their grid and domain metadata match.

If `restart_state.txt` exists, the solver resumes automatically from its
checkpoint. `numberOfSteps` then means additional steps, CSV files are
appended, and frame numbering continues. Matching `nx`, `ny`, and
`aspectRatio` are required; other physical settings can be changed between
invocations. A split stochastic run reproduces an uninterrupted run on the
same backend, hardware, FFT library, compiler, and thread/rank configuration.

The `randomEngine` and `randomDistribution` lines in `restart_state.txt` save
the state of the random generator and its normal distribution. Both records
must parse in full. An empty record or trailing data stops the restart before
the solver advances. To resume the exact trajectory after such an error, use
an intact copy of the metadata and the spectral checkpoint for the same frame.

Resuming requires `ns2d_restart_v4` metadata, an `NS2DCP2` spectral checkpoint,
and matching column headers in each diagnostic CSV being appended. To start
a new trajectory from a saved physical field, set `initialConditionFile` and
choose fresh data and output directories.

Output frames are journaled and committed atomically. On the next run, an
interrupted frame is rolled back automatically. For a new simulation, use new
`dataDirectory` and `outputDirectory` paths. `overwriteOutput` permits file
replacement, but does not turn a detected restart into a fresh run.

## Plotting and movies

The [`scripts/`](scripts/) directory contains Jupyter plotting notebooks for
vorticity, the separately reconstructed `u` and `v` velocity fields, spectra,
fluxes, and time diagnostics. The physical-field tools read `.dat` snapshots
or `.h5`/`.hdf5` snapshots directly (the latter requires Python `h5py`). It
also contains command-line MP4/GIF movie generators for the physical fields,
spectra, and fluxes. The notebooks support single frames, multiple frames, and
frame averages and write publication-ready PDF figures. Movie output supports
H.264 and H.265/HEVC through ffmpeg. Scalar diagnostics, spectra, fluxes,
selected modes, and forcing histories remain CSV. See
[`scripts/README.md`](scripts/README.md) for dependencies, configuration, and
examples.

## Code structure

```text
src/
  main.cpp                    shared executable entry point
  benchmark.cpp               warmed-up complete-timestep benchmark entry point
  parameters.cpp/.hpp         parse, validate, and record run settings
  spectral.cpp/.hpp           Fourier indexing and reality constraints
  fftw_utils.cpp/.hpp         base-grid FFTW transforms for I/O
  solver.cpp/.hpp             forcing, linear operator, and run orchestration
  host_stepper.hpp            shared host ETD/RK timestep orchestration
  parallel.hpp                shared threaded index traversal
  integrator.hpp              shared CPU/CUDA integration formulas
  diagnostics.cpp             spectra, fluxes, and forcing records
  hdf5_io.cpp/.hpp            optional HDF5 field reader/writer
  hdf5_export.cpp             HDF5-to-field/gnuplot conversion utility
  output.cpp/.hpp             snapshots, checkpoints, and restart loading
  output_transaction.cpp      atomic output recovery and run history
  backend.hpp                 common nonlinear-backend interface
  backend_cpu.cpp             FFTW/OpenMP advection backend
  backend_mpi.cpp             FFTW-MPI/OpenMP advection backend
  backend_cuda.cu             FP64 and mixed CUDA/cuFFT backends and GPU time stepping
benchmarks/
  run_benchmarks.py           calibrated multi-backend benchmark runner
  plot_benchmarks.py          README plot generator
  results.csv, system.json    raw trials and machine/build metadata
examples/
  quickstart.params           small reproducible example
tests/
  parameters.cpp              parameter parsing and validation tests
  numerics.cpp                numerical unit tests
  runtime_guards.cpp          transaction ordering and workspace reuse tests
  regression.py               output, restart, and backend regression tests
  hdf5_output.py              HDF5 round-trip and exporter tests
scripts/
  time_average.py             streaming time-window averages and scalar statistics
  ns2d_plotting.py            shared readers, styling, and velocity recovery
  *.ipynb                     physical and diagnostic PDF plotting notebooks
  movie_*.py                  MP4/GIF field, spectrum, and flux movies
```

Configuration text is converted at the input boundary into typed values such
as `Integrator` and `ForcingProfile`. Parsing, assignment, and cross-parameter
validation are separate steps, so the numerical code never interprets raw
configuration strings.

CMake compiles each backend variant once. Its solver, benchmark, and
backend-specific numerical tests all link the same compiled implementation.

Each backend owns its simulation state and time-integration workspace after
initialization. CPU uses the shared host stepper, MPI retains distributed slabs,
and CUDA keeps the complete timestep device-resident. `Solver` handles shared
forcing, output, restart, and run orchestration.
`Solver::prepareStochasticNoise` computes the weights for forced modes and
pairs the conjugate modes for compact noise storage. The linear operator and
stochastic noise scale are needed only during setup. In the CUDA backend,
`stageA_`, `stageB_`, and `stageC_` hold intermediate states, while `n1_`
through `n4_` hold stage derivatives. Each integrator allocates the stages it uses.

Named spectral components describe the four physical fields used to evaluate
the Jacobian consistently on CPU, MPI, and CUDA. All executables otherwise use
the same parameter, forcing, integration, diagnostic, and restart paths.

## Version history

| Version | Date | Changes |
| --- | --- | --- |
| `v0.5.0` | 2026-11-30 | Added independent diagnostic sampling, restart-persistent averages and cadence, version-4 restart metadata, burn-in/time-weighted analysis with scalar uncertainty estimates, scaled compensated accumulation and stricter input validation. Refreshed backend, CPU-thread and CUDA-graph benchmarks with 255 trials and preserved source provenance. |
| `v0.4.0` | 2026-10-08 | Unified backend time stepping, distributed MPI state, FFTW planning/wisdom, optional CUDA graphs, HDF5 field I/O/export, build provenance, CPU CI coverage, and defensive provenance, exporter, transaction, and workspace checks. |
| `v0.3.0` | 2026-10-04 | Added the mixed-precision CUDA path, reproducible multi-backend benchmarks and performance plots; clarified typed configuration and the CUDA implementation and expanded regression coverage. |
| `v0.2.0` | 2026-09-16 | Refactored the shared solver, reduced CUDA transfers for stochastic forcing and added plotting, diagnostic-notebook and movie tools. |
| `v0.1.0` | 2026-09-06 | Introduced the modern C++20 solver with shared CPU/OpenMP, MPI/OpenMP and CUDA implementations, unified builds, restartable output and numerical/regression tests. |

## License and citation

Copyright (c) 2022–2026 Jason Laurie. This project is distributed under the
[BSD 3-Clause License](LICENSE). Third-party dependencies, including FFTW,
remain subject to their own license terms.

If this software contributes to research or a publication, please cite it
using the metadata in [`CITATION.cff`](CITATION.cff).
