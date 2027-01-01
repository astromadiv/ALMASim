# Overview: what ALMASim does

ALMASim works on ALMA data in both directions. It takes real observations
from the ALMA archive to calibrated MeasurementSets and images, and it
simulates ALMA observations of a sky model down to visibilities and images.
The two meet in the noise models, which are measured on the real data and
used by the simulator, and in the round trip, which simulates what a real
image shows and images it as the real one.

This page maps every capability to the page that explains it. The
[command-line reference](cli.md) lists every command and option; the
[changelog](../CHANGELOG.md) holds the history.

## The whole chain

| Step | Command | Page |
|---|---|---|
| Find observations in the archive | `almasim metadata` | [Metadata](metadata.md) |
| List and download their products | `almasim products resolve`, `download`, `executions` | [Downloads](downloads.md) |
| Raw data to calibrated MeasurementSets | `almasim visibilities extract`, `unpack`, `calibrate` | [Downloads](downloads.md) |
| Check the MeasurementSets | `almasim visibilities flag-summary`, `spw-overview` | [Downloads](downloads.md) |
| Read how ALMA imaged them | `almasim image fetch-headers`, `parse-headers` | [Imaging](imaging.md) |
| Image them | `almasim image compute-parameters`, `image-from-ms`, `alma-selfcal`, `pb-correct` | [Imaging](imaging.md) |
| Measure the cleaning | `almasim image clean-quality` | [Imaging](imaging.md) |
| Measure the noise of real data and build a noise model | `almasim noise windows`, `extract`, `report`, `fit`, `aggregate` | [Noise models](noise_models.md) |
| Check and release a noise model | `almasim noise validate`, `compare`, `promote` | [Noise models](noise_models.md) |
| Simulate an observation | `almasim simulation` | [Simulation](simulation.md) |
| Simulate what a real image shows, and image it | `almasim image round-trip` | [Imaging](imaging.md) |
| Predict a model's visibilities | `almasim predict` | [Downloads](downloads.md) |
| Quick looks at products | `almasim preview integrate`, `wiener` | [Imaging](imaging.md) |
| Run any of these as a job | `almasim submit`, `almasim jobs`, `almasim serve`, `almasim mcp` | [Web console](console.md), [MCP server](mcp.md) |

## The ALMA archive

- **Queries.** `almasim metadata` queries the archive's ObsCore table over
  TAP, with a fallback across the ESO, NAOJ and NRAO services, by science
  keyword, band, source, project, array and more, with inclusion and
  exclusion filters. It writes one row per member observing unit set (MOUS),
  with stable column names, and optionally each MOUS's number of execution
  blocks and its DataLink products. See [Metadata](metadata.md).
- **Products.** `almasim products resolve` turns MOUS identifiers into the
  DataLink list of what the archive holds for them: raw data, product and
  auxiliary archives, readme. It can list the files inside the archives, so
  `almasim products download` fetches single files: the delivered images,
  their primary beams, the pipeline's `cont.dat`, the self-calibration
  tables. Downloads run in parallel over the three ALMA mirrors, with
  retries and integrity checks, and write a manifest.
- **Calibrated visibilities.** `visibilities unpack` imports each execution
  block's raw data into a MeasurementSet, and `visibilities calibrate`
  applies the calibration ALMA delivered: it restores the pipeline's final
  flags, replays the pipeline's `applycal` calls and splits out the science
  windows. Execution blocks ALMA delivered without calibration are skipped
  (the QA0 report says which). Each execution block runs in its own process,
  on Slurm or in turn, with `.done` and `.failed` markers that a rerun
  resumes from.
- **The delivery tree.** Everything lands in the folder layout ALMA delivers
  (`<project>/science_goal.*/group.*/member.*/`), with the MeasurementSets
  and ALMASim's own images in each member's folder, and an index
  (`ous_index.csv`) of every execution block. See
  [Downloads](downloads.md#the-delivery-tree).

## Imaging real and simulated data

`almasim image image-from-ms` images MeasurementSets with WSClean, one task
per spectral window and field, on Slurm or in turn. See [Imaging](imaging.md).

- **As ALMA imaged them.** `image fetch-headers` reads the delivered images'
  headers into the parameters ALMA's pipeline used (grid, cell, beam,
  weighting, clean threshold, channels, rest frequency), and `image-from-ms`
  images on them: the same channels, the same restoring beam, cleaned to the
  same threshold. The images can then be compared with ALMA's pixel by pixel.
- **A member from all its execution blocks.** `--by-member` regrids every
  execution block of a MOUS onto one LSRK channel grid and images them
  together, as ALMA's products are made.
- **Continuum and lines.** A two-pass continuum image per window; spectral
  cubes with a second clean pass inside a line mask; continuum subtraction
  in the visibilities, with the line-free channels found by ALMASim, taken
  from ALMA's `cont.dat`, or given; and the continuum of all the windows of
  a field together, as ALMA's aggregate continuum: each window weighted by
  its line-free bandwidth, the frequency the flux refers to in the header
  (`EFFFREQ`), the primary beam the mean of its channels' beams, and beside
  it the two-term image at the middle of the band
  as the ALMA pipeline makes it of a wide band, clean model and residual
  both, with the spectral index (`tt0`, `alpha`).
- **Cubes that fit the disk.** Each cube of a window (image, model,
  residual, primary-beam corrected, ...) is kept, removed or gzip-compressed
  by name (`--cube-remove`, `--cube-compress`); a compressed clean model is
  some two hundred times smaller. `image compress` and `image restore` do it
  to finished tasks and undo it, and every command reads the compressed
  cubes.
- **Self-calibration.** ALMASim's own phase and amplitude self-calibration
  (`--selfcal`), or the replay of the self-calibration ALMA's pipeline
  applied (`image alma-selfcal`).
- **Primary beam, provenance, quality.** Primary-beam-corrected images with
  the beam itself; every FITS header carries what made the image; `image
  clean-quality` measures the residuals and writes moment maps.

## Simulation

`almasim simulation` simulates single-pointing ALMA observations of a
metadata row: the 12 m and 7 m arrays and the total-power dishes, in the
execution blocks, tracks and antenna configurations of the observation. See
[Simulation](simulation.md) and [Interferometry](interferometry.md).

- **Skies.** Point, Gaussian, diffuse, molecular-cloud, Galaxy Zoo,
  Hubble and (from Python) TNG sources with a line spectrum, a background of
  faint galaxies or diffuse emission, serendipitous sources
  ([Sky models](skymodels.md), [Background](background.md)); or an external
  FITS cube, image or component table, simulated on its own grid, including
  the clean models of real images.
- **Products.** Model, dirty and visibility cubes with their beam and
  sampling; interferometric, total-power and combined images; an HDF5 shard
  ready for machine learning; a MeasurementSet (`--ms-export`) that WSClean
  and CASA read. `--visibilities-only` makes the MeasurementSet alone, for
  cubes too large to image in memory.
- **Reproducible.** One seed drives every random draw.
- **From Python.** The same stages as functions: `generate_clean_cube`,
  `simulate_observation`, `image_products`, `export_results`, or
  `run_simulation` for all of them.

## Noise models

A noise model is a versioned data file of selectable components, measured
on real calibrated ALMA data. See [Noise](noise.md) for the summary and
[Noise models](noise_models.md) for everything.

- **Components.** Ten, in two groups. *Thermal*: the radiometer noise per
  visibility, Tsys across the window (atmospheric lines, image band), the
  receiver's ripple, the correlation between channels, each antenna's own
  ripple and noise level. *Calibration*: what calibration leaves behind in
  the antenna gains, the slow and fast atmospheric phase and each baseline's
  own errors.
- **Released models.** `alma@1` to `alma@8`; `alma` alone is `alma@8`, set
  from the measurements of 248 real spectral windows across the ALMA bands
  and validated on 100 windows. A site keeps its own
  models beside them.
- **Using one.** `almasim simulation --noise-model alma`, with
  `--noise-only` and `--noise-without` to choose components or groups. A
  simulation without a model adds thermal noise from the PWV.
- **Making one.** `noise extract` measures real windows, `noise fit` fits
  the calibration residuals through the simulator, `noise aggregate` writes
  a candidate, `noise validate` simulates each window as it was observed
  and images it as the real one was, `noise compare` judges it against the
  real noise, and `noise promote` releases it.

## The round trip

`almasim image round-trip` closes the loop on a real member: each imaged
window's clean models become a sky model, the simulator observes it with
the member's own setup and a noise model, and the result is imaged exactly
as the real window was, on the same grid, with the same beam, clean limits
and continuum treatment. The real and the simulated products carry the
names of ALMA's delivered images, side by side, cubes and continuum alike.
See [Imaging](imaging.md).

## Running ALMASim

- **Runs.** Any command runs as a job with `almasim submit`: a Slurm job, or
  a process on the same machine where there is no Slurm. A run is a folder
  with its command, state and logs; `almasim jobs` lists, follows, cancels
  and resubmits them; runs can wait for other runs. A site profile says
  where commands run and with what. See [Web console](console.md).
- **Web console.** `almasim serve` is a browser interface to the same runs:
  forms for every command, the archive, imaging and simulation workflows,
  the noise-model chain, a products viewer, live logs, the team's runs. It
  runs per user on a cluster's login node, behind an SSH tunnel or inside
  Open OnDemand.
- **AI assistants.** `almasim mcp` gives an assistant the commands as tools:
  it reads the commands and their options from the CLI itself, submits and
  follows runs, and reads this documentation (`list_docs`, `read_doc`). See
  [MCP server](mcp.md).
- **Compute.** Inside a command, work fans out over local processes, Dask,
  a Slurm-backed Dask cluster or Kubernetes
  ([Compute backends](compute.md), [Slurm scheduler](slurm_scheduler.md)).
- **Checks.** `almasim doctor` checks what jobs need (Python, CASA,
  python-casacore, WSClean, Slurm); a golden regression gate in CI runs the
  whole chain on a fixture and compares every product with a baseline.

## Writing about ALMASim

To write a report on ALMASim, read this page, then the page of each
capability for how it works and what it produces, and the
[changelog](../CHANGELOG.md) for what was added when. The numbers a report
needs are in the pages themselves: the noise models' components, values and
validation in [Noise models](noise_models.md), the imaging defaults and
products in [Imaging](imaging.md), the archive columns in
[Metadata](metadata.md). With the MCP server, `list_docs` and `read_doc`
serve all of them.
