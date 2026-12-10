# Plotting and movies

These tools read the solver's field snapshots and diagnostic CSV files.
The notebooks write publication-ready PDF figures, while the command-line
movie generators produce MP4 or GIF animations. The physical-field tools read
vorticity snapshots in either text (`.dat`) or self-describing HDF5
(`.h5`/`.hdf5`) form and recover velocity spectrally from

```math
\omega=\Delta\psi,\qquad u=-\partial_y\psi,\qquad v=\partial_x\psi.
```

No additional velocity output from the solver is required.

## Requirements

The plotting tools require Python 3, NumPy, and Matplotlib. Direct HDF5 input
also requires `h5py`, and the notebooks require Jupyter. The statistical
averaging command uses the Python standard library. Install the optional Python
reader with `python -m pip install h5py`. PDF plots use external LaTeX by
default. Set `USE_TEX=False` in a notebook when LaTeX is unavailable. MP4
output also requires `ffmpeg`; GIF output uses Matplotlib's Pillow writer.

Paths default to `data/`, `output/`, and `figures/`. The quick-start example
uses `data/quickstart_modern/` and `output/quickstart_modern/`, so set those
paths explicitly in the notebook configuration cells or movie arguments.

## Plotting notebooks

- `vorticity.ipynb` writes separate vorticity, horizontal-velocity, and
  vertical-velocity PDFs.
- `spectra.ipynb` writes separate energy and enstrophy spectrum PDFs.
- `fluxes.ipynb` writes a two-panel energy/enstrophy flux PDF.
- `diagnostics.ipynb` writes one energy/enstrophy PDF and one dissipation-rate
  PDF.

Edit the clearly marked **Configuration** cell near the top of each notebook.
The physical-field, spectrum, and flux notebooks support `MODE='single'`,
`'multiple'`, or `'average'`. `FRAMES=None` uses the range controlled by
`FRAME_START`, `FRAME_STOP`, and `FRAME_STRIDE`; negative entries such as
`FRAMES=[-1]` select from the end. Spectrum and flux notebooks can select the
solver's running segment means with `USE_SEGMENT_MEAN=True`.

Launch Jupyter from the repository root or from `scripts/`:

```bash
jupyter notebook scripts/vorticity.ipynb
```

For quick-start output, change the input paths in the configuration cell to
`ROOT / 'data/quickstart_modern'` and
`ROOT / 'output/quickstart_modern/...'`. The diagnostics notebook supports
inclusive `TIME_RANGE` and `FRAME_RANGE` selections, an optional rolling
average, and `INTEGRATE_OVER_AREA=True` to convert the solver's spatially
averaged quantities and rates into domain integrals. The default plots densities.

## Movies

All three movie commands accept the same frame and rendering options.
Use `--frames 1 4 -1` to select frames 1, 4, and the last available frame
in that order. Alternatively, `--start 1 --stop 100 --stride 2` takes every
second available frame in the inclusive range. Rendering defaults to 12 fps
and 140 dpi. Override these with `--fps` and `--dpi`. Each command lists its
quantity-specific options with `--help`.

```bash
python scripts/movie_vorticity.py \
    --data-dir data/quickstart_modern \
    --parameters output/quickstart_modern/resolved_parameters.txt \
    --diagnostics output/quickstart_modern/diagnostics.csv \
    --quantity all --output figures/fields.mp4 --no-tex

python scripts/movie_spectra.py \
    --input output/quickstart_modern/spectra.csv \
    --start 1 --stop 100 --stride 2 \
    --output figures/spectra.mp4 --no-tex

python scripts/movie_fluxes.py \
    --input output/quickstart_modern/fluxes.csv \
    --segment-mean --codec h265 --output figures/fluxes.mp4 --no-tex
```

Omit `--frames`, `--start`, and `--stop` to animate every available frame.
The physical-field movie accepts `--quantity vorticity`, `u`, `v`, or `all`.
It uses one global color scale by default; `--color-scale first` avoids the
all-frame pre-scan and `--color-scale dynamic` rescales every frame.  Set the
output suffix to `.gif` to use the Pillow writer; `--codec` is then ignored.

When the same frame exists as both `.dat` and `.h5`, the plotting tools choose
the text file to preserve compatibility on systems without `h5py`. If only an
HDF5 snapshot is present, its stored domain lengths and time are used when the
parameter or diagnostics files are absent.

## HDF5 conversion and CSV diagnostics

The compiled converter turns a vorticity HDF5 snapshot back into the solver's
text layout or into `x y vorticity` columns for other plotting programs:

```bash
./build/release/ns2d_hdf5_export vorticity_00000010.h5 frame.dat
./build/release/ns2d_hdf5_export \
    vorticity_00000010.h5 frame.gnuplot --format gnuplot
```

HDF5 is limited to physical vorticity snapshots. `diagnostics.csv`,
`spectra.csv`, `fluxes.csv`, optional `modes.csv`, and forcing histories remain
ordinary CSV files and continue to use the existing readers.

## File summary

| Script | Output |
| --- | --- |
| `vorticity.ipynb` | Separate vorticity, `u`, and `v` PDFs |
| `spectra.ipynb` | Separate energy and enstrophy spectrum PDFs |
| `fluxes.ipynb` | Two-panel energy/enstrophy flux PDF |
| `diagnostics.ipynb` | Quantity and dissipation-rate PDFs |
| `movie_vorticity.py` | Vorticity and/or velocity MP4/GIF |
| `movie_spectra.py` | Energy/enstrophy spectrum MP4/GIF |
| `movie_fluxes.py` | Energy/enstrophy flux MP4/GIF |

`ns2d_plotting.py` contains the shared text/HDF5 readers, frame selection,
movie options, velocity reconstruction, plotting style, and animation writer.

## Statistical averages and burn-in

The solver writes two sets of means to the spectra and flux CSVs.
The `*_average` columns accumulate scheduled diagnostic samples across restarts.
The `segment_mean_*` columns average output events within one invocation.
For a separate time window, run `time_average.py` on the instantaneous columns.

```bash
python3 scripts/time_average.py --input-dir output/my_run \
  --start-time 10 --end-time 100 --output-dir analysis/my_run_t10_100
```

The output directory must be new. `averages.dat` is a whitespace-delimited table
with wavenumber, mean energy spectrum, mean enstrophy spectrum, mean energy flux,
and mean enstrophy flux. `summary.json` records the actual selected endpoints,
frame count, averaging rule, selection hash and scalar statistics. Signed fluxes
and all bins are preserved. Inputs are never modified. NumPy is not required.

The default `--averaging trapezoid` integrates over actual saved simulation
times, including unequal intervals at restart boundaries. Bounds select saved
frames inclusively; the tool does not extrapolate or interpolate to the requested
endpoints. A single selected frame returns its instantaneous values. Use
`--averaging samples` for an equal-weight snapshot mean. This is also how the
existing plotting notebooks define `MODE='average'`.

Spectra and flux frames must agree in frame number, time and wavenumber grid.
Selected scalar diagnostic frames/times must match them as well.
Duplicate/overlapping restart branches, partial frames, changing grids and
non-finite instantaneous values are rejected. Repeated concatenated CSV headers
are accepted only when their instantaneous-column ordering is consistent. Spectral processing streams one frame at a time with memory
proportional to the number of bins. Scalar histories use compact double arrays for correlation
analysis. Offline averages use the instantaneous columns.

Scalar energy, enstrophy and dissipation summaries include the selected mean,
sample standard deviation, an initial-positive paired autocorrelation estimate,
an effective sample count and a nonoverlapping batch-means standard error when
there are at least four batches. Correlation estimates require at least 16
regularly spaced, nonconstant observations. Short, constant or irregular records
receive no effective sample count or standard error. The batch error describes
the **scalar sample mean**, not spectral bins or an irregularly time-weighted
mean. Early/late drift is a screening diagnostic; `no_drift_detected` does not
establish stationarity. Correlation estimates are limited to a quarter of the
record and at most 2,000 lags; use longer records and compare burn-in choices.
The equal-spacing requirement follows the
[NIST autocorrelation definition](https://itl.nist.gov/div898/handbook/eda/section3/eda35c.htm).

The reported statistical inefficiency is `g = 1 + 2*sum(rho_lag)`, truncated
at the first nonpositive lag pair. The integrated autocorrelation time is
`g*sampling_interval/2`, and the effective sample count is `samples/g`. The
`autocorrelation_truncated` flag indicates that the lag cap was reached before
a nonpositive pair; estimates can then miss slower correlations.


Offline statistics use saved instantaneous rows, so unsaved online samples are
not available for a new burn-in selection. Weighted spectral sums use scaled,
compensated accumulation to retain signed cancellation and avoid overflowing
representable means. Scalar spread/correlation calculations operate on scaled
deviations, allowing very large or very small finite input magnitudes.
