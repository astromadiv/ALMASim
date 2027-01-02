# Simulation

This page describes the main ALMASim simulation workflow.

## Simulation Model

ALMASim simulates a single-pointing ALMA observation: it builds a model sky cube, observes it with the interferometer (and total power, when the observation has it), and reconstructs image-domain products from the result.

The central service is the package [`src/almasim/services/simulation/`](../src/almasim/services/simulation/):

| Module | Holds |
|---|---|
| `params.py` | `SimulationParams` and its coercion |
| `context.py` | `RunContext`: log, status and cancellation callbacks, and the sky's random generator |
| `rng.py` | `run_rng()`: one independent random stream per part of a run, all from `SimulationParams.seed` |
| `geometry.py` | `CubeGeometry`, `resolve_cube_geometry()`, `estimate_simulation_footprint()` |
| `spectral_setup.py` | redshift, rest frequency, continuum and line fluxes |
| `input_cubes.py` | the input sky-model cubes of a path, and the metadata rows each belongs to |
| `skymodel_stage.py` | the model cube: sky model, background, serendipitous sources |
| `background.py` | `generate_background_cube()` |
| `metadata.py` | the parameter record, run metadata and effective SNR |
| `planning.py` | the observing runs: one per execution block of each interferometric configuration, one per total-power configuration |
| `stages.py` | `generate_clean_cube()`, `simulate_observation()`, `image_products()` |
| `export.py` | `export_results()` |
| `pipeline.py` | `run_simulation()` |

The command line runs the same stages: `almasim simulation` (options in the [command-line reference](cli.md#almasim-simulation)), and the web console's [Simulate page](console.md#simulate) submits it as a job.

## Main Entry Points

- `SimulationParams`
- `generate_clean_cube()`
- `simulate_observation()`
- `image_products()`
- `export_results()`
- `run_simulation()`
- `write_ml_dataset_shard()`
- `estimate_simulation_footprint()`

All of them are exported by `almasim.services.simulation`; all but `estimate_simulation_footprint()` are also re-exported at package level from [`src/almasim/__init__.py`](../src/almasim/__init__.py). The package also exports what the stages work with: `CleanCubeStage` (the first stage's result), `CubeGeometry` and `resolve_cube_geometry()`, `generate_background_cube()`, `resolve_source_pixel_position()`, `RunContext` and `SimulationCancelled`.

## Staged Workflow

### 1. `generate_clean_cube()`

This stage:

- resolves the cube geometry from the metadata and any overrides: frequencies, channel width, beam, field of view, cell size and cube dimensions
- resolves the source spectrum: redshift, continuum and line fluxes
- builds the model cube from the chosen [sky model](skymodels.md), or loads an external one
- places the target at the phase center, shifted by optional source offsets in arcseconds
- adds an optional [background sky](background.md) and optional serendipitous sources
- resolves the effective SNR
- plans the observing runs and their per-channel noise
- records the parameter summary and run metadata

It returns a `CleanCubeStage`.

### 2. `simulate_observation()`

This stage:

- runs one interferometric simulation per [execution block](#execution-blocks) of each interferometric configuration (12 m, 7 m)
- runs one total-power simulation per TP configuration
- combines the runs into one interferometric and one total-power result, weighted by integration time
- returns the model cube, dirty cubes, model and dirty visibilities, beam cubes, sampling and UV mask cubes, the visibility table and the per-configuration results

It writes no file: the runs' products stay in memory, and `export_results()` writes the combined observation.

The channel imager is `imaging_algorithm="legacy"` (`--imaging-algorithm legacy`), the only one: `ducc0` is refused when the interferometer is built.

The interferometer and total-power simulations are described in [Interferometry](interferometry.md); their noise in [Noise](noise.md).

### 3. `image_products()`

This stage builds deterministic image-domain products from the measurement-stage outputs:

- the interferometric image cube (`int_image_cube`): a Wiener deconvolution of the dirty cube
- the total-power image cube (`tp_image_cube`): the TP dirty cube
- the TP+INT combined cube (`tp_int_image_cube`): a feather merge of the two, or whichever of them exists

With several interferometric configurations the result also holds each one's own Wiener image, `per_config_image_results`.

See [Imaging and Combination](imaging.md) for these products and for the reference WSClean imaging of simulated MeasurementSets.

### 4. `export_results()`

This stage:

- writes `antenna.cfg` (one per configuration, in `config_<n>/`, when there are several)
- writes the interferometric cubes of the whole observation, its execution blocks and configurations combined: model, dirty, model and dirty visibilities, beam, sampling, UV mask and U/V
- writes the image-domain, TP and background cubes in the configured save mode
- writes the parameter summary `sim_params_<idx>.txt`
- writes the simulated visibilities as a MeasurementSet and/or an NPZ file, when requested
- writes the ML shard, when `ml_dataset_path` is set

The files of the first four items are written when outputs are persisted (`persist=True` and a `save_mode` other than `memory`); [Outputs](#outputs) names them.

## Full Run

`run_simulation()` runs the whole sequence, checking for cancellation between stages:

1. generate the clean cube
2. simulate the observation
3. reconstruct image products
4. export results

A cancelled run raises `SimulationCancelled`.

## Execution Blocks

A metadata row's `Int.Time` is the MOUS's total time on source. ALMASim observes it in execution blocks: the row's `n_executions` when the metadata has it (see `almasim products executions`), otherwise blocks of at most 3000 s. Each block is a track of its own on its own day, with its own draw of the MOUS's antennas. `SimulationParams.executions` (`--executions` on the command line) simulates only the first blocks; by default all of them are simulated.

Each block's track ([`interferometry/observing.py`](../src/almasim/services/interferometry/observing.py), `execution_track`) is laid out as ALMA's blocks lay out theirs on the 70 MADIV-16 windows of the noise study:

| Part of the track | Default | Parameter (option) | On the 70 windows |
| --- | --- | --- | --- |
| hour angle at its middle | drawn with the run's seed (its `observation_seed` when it has one), uniformly within ±2.5 h where the whole track stays above 30° elevation; transit for a source that never rises that high | `hour_angle_h` (`--hour-angle`, hours) | median \|HA\| 1.24 h |
| scans | the time on source in scans of about 170 s | `scans` (`--scans`) | median 167 s between gaps |
| span, first scan's start to last scan's end | 1.27 times the time on source, never less than it | `track_span_s` (`--track-span`, seconds) | median 1.27 |

The samples observe the block's time on source in full. Their length is the shortest of 6, 8.064, 18.144 and 30.24 s that keeps the simulated blocks within 200 samples (30.24 s when none does), stretched or shrunk so that a whole number of them fills the time on source: a 16 s block is three samples of 5.4 s, a 4 s block one of 4 s ([`observing.py`](../src/almasim/services/interferometry/observing.py), `exact_samples`). A metadata row's `sample_time_s` column (`SimulationParams.sample_time_s`) sets the length instead, stretched or shrunk in the same way; `noise validate` gives each window its MS's integration time. Each visibility's radiometer noise is over its sample's length.

The scans share the samples evenly and are spread evenly over the span; the gaps between them stand for the calibrators' scans and the other fields'. A metadata row can give the three values as `hour_angle_h`, `track_span_s` and `scans` columns; `noise validate` gives each window the track its MS measured. With a noise model's radiometer noise, the target's mean elevation over the track sets the Tsys (`elevation_deg` overrides it).

The track sets the uv coverage, and with it the beam's sidelobes and how much noise cleaning removes. A block observed in one stretch at transit has a tighter coverage and stronger sidelobes than ALMA's: on window 1 of the noise study, observed in one stretch at transit, cleaning lowers the simulated continuum's noise to 0.71 of its dirty image's, and the real continuum's (ten scans over 57 minutes) to 0.83.

## Simulation Parameters

`SimulationParams` includes:

- source and project metadata
- pointing coordinates
- ALMA band and frequency support
- continuum and line sensitivity metadata
- PWV and integration time
- execution blocks (`n_executions`, `executions`)
- source type, and the external model's path for the external source types
- optional manual cube-dimension overrides (`n_pix`, `n_channels`)
- the instrument geometry (`instrument_geometry`: `legacy` or `planner`)
- optional manual SNR override
- the noise model (`noise_model`; see [Noise models](noise_models.md#using-a-noise-model-in-a-simulation))
- background mode, level and seed
- explicit source offsets
- the random seed (`seed`)
- output, MeasurementSet export and compute settings

`SimulationParams.from_metadata_row()` builds the parameters from a metadata row; keyword arguments supply everything else and override the row's optional values.

## Auto-Derived Parameters

If you do not override them, ALMASim derives:

- the channel width from the archive's spectral resolution: where the resolution is on ALMA's correlator grid the channels are narrower than it (half of it, unaveraged), and a resolution off that grid is taken as the channel width itself ([`instrument/channels.py`](../src/almasim/services/instrument/channels.py), `channels_from_resolution`; see [Noise](noise.md))
- `n_channels` from the spectral window's bandwidth and that channel width
- the cell size: a fifth of the synthesized beam with the `legacy` geometry; an eighth with the `planner` geometry, which also takes the primary beam as the field of view instead of the metadata's
- `n_pix`: a power of two covering 1.5 times the field of view
- the effective SNR from the metadata sensitivities (`Line_sens_10kms_mJybeam` over `Cont_sens_mJybeam`, clipped to 1–100; 5 with only a continuum sensitivity, 1.3 with neither)

A given `n_pix` is rounded to a power of two and sets the cell size as the field of view over `n_pix`; a given `n_channels` sets the bandwidth. The command line passes them (`--n-pix`, default 128; `--n-channels`, default 32), except with an `--input` cube, which sets its own grid: both stay unset, and giving either is a usage error. An input cube's window is the one of the row's frequency support that holds the cube's centre frequency (where windows overlap, the first whose channels are as wide as the cube's): a member's windows differ in resolution, so it need not be the window the row's frequency falls in. A cube whose channel width is that window's to within 1% (a real image's axis, the window's channels in LSRK, which the pipeline grids up to 0.2% wider in its narrowest windows) has the window's channels: their averaging, and the noise bandwidth of the radiometer equation, wider than the channel as ALMA's smoothing makes it. A cube of any other width, or one no window holds, has channels of its own, whose noise bandwidth is their width. From Python, leave them `None` to derive them.

## Source Spectrum

A model source (every source type but the external ones) is a continuum plus emission lines at a redshift ([`spectral_setup.py`](../src/almasim/services/simulation/spectral_setup.py), [`astro/spectral.py`](../src/almasim/services/astro/spectral.py)):

- `redshift` places the lines. Without it, `rest_frequency` (GHz; the lowest of a list) gives the redshift that puts that line at the row's frequency. With neither, a `point` source is at redshift 0 and any other source type is an error.
- The continuum is the source type's SED, scaled to `lum_infrared` (10^12 when not given), over the cube's band.
- The lines come from the line catalogue: `line_names` chooses them by name, otherwise `n_lines` of them (1 when not given), among the lines the redshift puts in the band. Each line's flux follows its catalogue ratio to the infrared luminosity, drawn within the ratio's error with the run's seed.

On the command line each row's redshift comes from the catalogue: the line whose rest frequency is nearest at or above the row's `Freq` sets it (`with_redshifts`). A row whose frequency is above every catalogue line has no redshift, and the command refuses it for a model source. `--n-lines` sets the number of lines.

An external sky model brings its own spectrum: no continuum and no line is added.

## Reproducibility

`SimulationParams.seed` seeds every random draw of a run: the sky model, the interferometric and total-power noise, the background, the execution blocks' antennas, the receiver ripple and the MeasurementSet's per-hand noise. Each part draws from its own stream, so a change in how many numbers one part draws never shifts another's. Without a seed every stream draws fresh entropy.

`SimulationParams.observation_seed` (`--observation-seed`) seeds, in place of `seed`, the draws that lay out the observation: each execution block's track and its antennas. Runs that simulate the windows of one observation apart share it and differ in `seed`, so they observe on the same tracks with the same antennas, each with its own noise; `image round-trip` simulates a member's windows so. Without one, the run's seed lays out the observation too.

On the command line, `--seed` is the base seed. A run's seed is `seed + row index × simulations per row + repeat`: with one simulation per row, row `i` of the CSV uses `seed + i` whichever rows the invocation simulates (`--row-idx 3` uses `seed + 3`), and the command prints each run's seed. Several `--input` cubes of one row share that row's seed.

A run's outputs do not record `seed`. The parameter record and the run metadata hold `background_seed`, which the command line sets to the run's seed unless `--background-seed` gives another; from Python, keep the seed with the parameters to repeat a run.

## Preflight Estimate

`estimate_simulation_footprint()` computes, with the same geometry resolver as the run:

- resolved pixel count
- resolved channel count
- cell size
- beam size
- raw cube size in GiB (real and complex)
- a rough raw footprint of the standard outputs

The web console's Simulate page uses it for its pre-run estimate.

## Outputs

Depending on the run configuration, ALMASim can produce:

- model (clean) cube
- dirty cube
- model and dirty visibilities
- beam cube
- total sampling cube
- UV mask cube
- U/V coordinate cubes
- per-configuration interferometric results
- TP products
- interferometric, TP and TP+INT image cubes
- background cube
- simulated MeasurementSet
- ML HDF5 shard

### Files

With outputs persisted, each product is `<product>_<idx>` with the save mode's extension, in the run's folder: `output_dir`, or `output_dir/<output_subdir_name>` when the run has a folder of its own (on the command line, `<project-name>_<run>` when an invocation makes several runs).

| Product | File stem | `fits` | `npz` | `h5` |
|---|---|---|---|---|
| model cube | `clean-cube` | `clean-cube_<idx>.fits` | `.npz` | `.h5` |
| dirty cube | `dirty-cube` | `.fits` | `.npz` | `.h5` |
| dirty visibilities | `dirty-vis-cube` | `dirty-vis-cube_real<idx>.fits`, `dirty-vis-cube_imag<idx>.fits` | `.npz` | `.h5` |
| model visibilities | `clean-vis-cube` | `clean-vis-cube_real<idx>.fits`, `clean-vis-cube_imag<idx>.fits` | `.npz` | `.h5` |
| beam, sampling, UV mask, U and V cubes | `beam-cube`, `totsampling-cube`, `uv-mask-cube`, `u-cube`, `v-cube` | one `.fits` each | one `.npz` each | together in `measurement-operator_<idx>.h5` |
| interferometric, TP and TP+INT image cubes | `int-image-cube`, `tp-image-cube`, `tp-int-image-cube` | `.fits` | `.npz` | `.h5` |
| TP dirty cube | `tp-dirty-cube` | `.fits` | `.npz` | `.h5` |
| background cube | `background-cube` | `.fits` | `.npz` | `.h5` |
| antenna configuration | `antenna.cfg` (in `config_<n>/` with several configurations) | text | text | text |
| parameter record | `sim_params_<idx>.txt` | text | text | text |

`save_mode="both"` writes the FITS and the NPZ files. A cube a run does not have (no total power, no background) is not written. `sim_params_<idx>.txt` is written in `output_dir` itself, also when the products go in a run's own folder. Two `--input` cubes of one metadata row share `<idx>`: their products are apart in their own folders, and they write the same `sim_params_<idx>.txt`.

### ML shard

`write_ml_dataset_shard()` writes one HDF5 file per run, at `ml_dataset_path`: the datasets `clean_cube`, `dirty_cube`, `dirty_vis` and `uv_mask_cube` (gzip-compressed) and the attribute `metadata_json`, the run metadata as JSON. A visibilities-only run writes none.

The command line writes one for every run, at `--ml-shard-path` (default `~/almasim_outputs/ddrm_training_sample.h5`). When an invocation makes several runs each takes its own file, the path's name followed by `_row<NNNN>_sim<NNN>`, or `_row<NNNN>_<cube>_sim<NNN>` with input cubes.

### MeasurementSets

`export_results()` writes the run's visibility table according to `ms_save_mode`:

| `ms_save_mode` | Writes |
|---|---|
| `msv2` (the `SimulationParams` default) | a CASA MeasurementSet, `<project_name>_<idx>.ms`, or at `ms_export_dir` when set: the MS's own path, not a folder for it |
| `npz` | `<project_name>_<idx>_vis.npz` |
| `both` | both |
| `none` | nothing (unless `ms_export=True`, which writes an MS) |

Writing an MS needs `casatools` or `python-casacore`. The MS records the `OBSERVE_TARGET#ON_SOURCE` intent, each antenna's dish diameter, one observation per execution block, and each row at the time its UVW were computed for (a track around the source's transit at ALMA on the block's day), and Stokes I in both hands: XX and YY each carry their own noise, at each visibility's own sigma and with the window's channel correlation (as two real polarisations, each smoothed by the correlator on its own), and (XX + YY) / 2 is the simulated Stokes I. WEIGHT is `1 / mean(sigma^2)` over a row's channels, half of Stokes I's per hand, with each baseline's own noise scale when the noise model has `antenna_ripple` or `antenna_sefd`. With a noise model, its identity is recorded in the `HISTORY` table.

Each row's model visibility is predicted from the model at the row's own
(u, v, w) (ducc0's `dirty2vis`), so emission anywhere in the field lands where
the model has it when the MS is imaged; in an array of two dish sizes each
kind of baseline sees the model through its own dishes' beams. The dirty
image and the dirty visibilities are made on the simulator's uv grid.

With `visibilities_only` (`--visibilities-only`, which needs `--ms-export`)
the run makes the MS alone. A channel's images are dropped as it is
simulated, and no ML shard is written: the run needs the memory of the input
cube and the visibilities, about a hundredth of the image cubes'. The results
hold a cube of one empty pixel per channel in place of each dirty, beam,
sampling, model and visibility cube; with a `save_mode` other than `memory`
those placeholders are what the interferometric product files hold, so the
mode goes with `--save-mode memory`. This is the mode for observing a large
`--input` cube, such as a clean model of a real observation
([External Sky Models](skymodels.md#external-sky-models)).

`almasim simulation --ms-export` writes each run's MS, `<project-name>_<run>.ms`, in `--output-dir` (in the run's own folder when there are several runs and products are kept), with any `--save-mode`, `memory` included. Before the first run it checks for an MS writer: without casatools or python-casacore it prints how to install one and, in a terminal, offers to install python-casacore into the running environment (`uv pip`, or `pip`); a job without a terminal stops there. With casatools it first points CASA at its runtime data, `--casa-data-root` (the site profile's on a cluster) or `<output-dir>/.casa-data`, downloaded once when missing: without it casatools fails to load, and python-casacore, loaded after it in the same process, aborts it.

## Runs of the Command Line

`almasim simulation` makes one run per chosen metadata row and repeat (`--simulations-per-row`), named `<project-name>_<run>` with `run = row index × simulations per row + repeat`.

With `--input` the runs are the input cubes ([`input_cubes.py`](../src/almasim/services/simulation/input_cubes.py)). The input is one FITS file or a folder: an imaging run's folder gives each window's `wsclean-cube-model.fits` (or `.fits.gz`), any other folder every FITS file. Each cube is matched to the metadata rows of the observation its path names: a member OUS uid, or an execution block uid looked up in the resolved products (`--products-csv`, or the products CSVs beside the metadata CSV). Every matched cube is one run per repeat, named `<project-name>_<cube label>_<repeat>`, and `--row-idx` keeps the cubes of that row. The command prints how many cubes match no row, with one of them; a single cube whose path names no observation is simulated with the chosen rows; several cubes of which none matches is a usage error.

## Persistence Modes

ALMASim supports:

- standard persisted file output (`save_mode` `fits`, `npz`, `h5` or `both`)
- pure Python mode with `persist=False`
- `save_mode="memory"` to keep every product in memory
- ML shard export even when standard outputs are skipped

In pure Python and memory modes, the products are returned in the result dictionary only; the MeasurementSet and the ML shard are still written when requested. The command line defaults to `--save-mode memory`, which writes only the ML shard (`--ml-shard-path`); `--save-mode fits` (or `npz`, `h5`) writes the standard outputs as well. `--persist-standard-outputs` alone keeps no product: with `--save-mode memory` nothing but the shard and a requested MS is written.
