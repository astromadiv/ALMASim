# Imaging and Combination

This page describes ALMASim's image-domain products and its imaging of
MeasurementSets with WSClean.

## Location

Imaging code lives in [`src/almasim/services/imaging`](../src/almasim/services/imaging):

| module | contents |
|---|---|
| `reconstruction/` | the in-memory image products of a simulation: Wiener deconvolution and preview, TP/INT merging, cube regridding |
| `ms_geometry.py` | `compute_imaging_parameters`: the WSClean geometry of every (spectral window, field) of an MS |
| `image_headers.py` | the delivered images' headers and the imaging parameters read from them (`fetch-headers`, `parse-headers`) |
| `wsclean_plan.py`, `wsclean/` | WSClean command lines, the cube channel plan, the per-task run |
| `options.py`, `products.py` | the options of a run and the combinations it refuses; the products' file and column names |
| `member_plan.py` | a member's parameter rows merged per window and field, for `--by-member` |
| `batch_runner.py`, `task.py`, `markers.py` | running the tasks on `sync` or `slurm`, their `.done`/`.failed`/`.log` files |
| `ms/` | the single-window MS each task images, and a member's combined one |
| `cube.py` | the channel images stacked into cubes, and the cube's line mask |
| `uv_contsub.py`, `continuum.py` | the continuum fitted to the visibilities and subtracted, the line-channel search, the image-plane subtraction |
| `selfcal/`, `primary_beam.py` | self-calibration (ALMASim's own and the replay of ALMA's), primary-beam correction |
| `aggregate.py`, `band_centre.py` | the continuum image of a field's windows together; the two-term image at the middle of the band, with its model, its residual and its spectral index |
| `round_trip.py` | a member's round trip through the simulator, and its products' names |
| `cont_dat.py` | the ALMA pipeline's line channels (`cont.dat`) for `--pipeline-line-free` |
| `provenance.py` | the OUSs, execution blocks and WSClean commands in every product's FITS header |
| `quality/` | the cleaning-quality statistics and moment maps of `image clean-quality` |

## Simulation image products

`build_image_products()` in
[`reconstruction/`](../src/almasim/services/imaging/reconstruction) turns a
simulation's dirty and beam cubes into:

- the interferometric image cube (Wiener-deconvolved, one per array
  configuration too)
- the total-power image cube
- the TP+INT combined cube (feather-style merge; the INT or TP cube alone
  when only one exists)

The same package holds the deterministic tools behind them:

- `wiener_deconvolve_cube`: Wiener-style deconvolution per channel
- `feather_merge_cube` and `match_tp_to_int_flux_scale`: TP/INT merging
- `regrid_cube_to_match` and `convolve_cube_with_beam`: per-channel cube
  operations
- `clean_beam_cube`: a Gaussian clean beam per channel, fitted to the central
  lobe of each PSF

These in-memory products stay available for machine-learning work. The
reference imaging of a simulation is WSClean on its MeasurementSet (below).

## Wiener preview

`wiener_preview()` is the quick look behind `almasim preview wiener` and the
web console's *Products* page. For each spectral channel it returns:

- `model`: the Wiener model (`wiener_deconvolve_cube`, regularised by
  `epsilon`, default `1e-3`)
- `residual`: the dirty cube minus the model convolved with the
  peak-normalised dirty beam
- `restored`: the model convolved with the clean beam, plus the residual
- `clean_beam`: the Gaussian clean beam of each channel (`clean_beam_cube`)

`almasim preview wiener <dirty> <beam> <output_dir>` writes
`wiener-model.fits`, `wiener-restored.fits` and `wiener-residual.fits`.

## Integrated preview

`almasim preview integrate <product> <output.fits>` collapses a product along
its spectral axis into one 2D FITS image, the map the console's *Products*
page shows. The product is a FITS file (`.fits`, `.fit`, `.fts`), an `.npz`
file of a simulation (its model, dirty, clean, beam or visibility cube; the
first array of a file with none of those names), or a MeasurementSet (a
`.ms` folder), whose visibilities are gridded on the fly into a dirty
visibility cube. Any other file, an HDF5 shard included, is refused as an
unsupported type.

- `--method sum` (the default, a moment-0 style map) or `mean`.
- `--channel-start` and `--channel-end` bound the channels taken, both
  included; by default all of them.
- `--complex-part` chooses what a complex cube shows: `real` (the default),
  `imag`, `magnitude` or `phase`.

The image's header records the product's name, the method and the channel
range (`SOURCE`, `METHOD`, `CHANSTRT`, `CHANEND`).

## Reference imaging of simulations

WSClean on the simulated MeasurementSet is the reference imaging for
simulations. The MS writer records the `OBSERVE_TARGET#ON_SOURCE` intent, each
antenna's dish diameter, and two hands built from Stokes I (XX = I + d and
YY = I − d, with d independent noise at each visibility's own level, so
(XX + YY) / 2 is still I), so the archive commands below (`compute-parameters`, `image-from-ms`, `clean-quality`) run on a
simulated MS as they do on archive data.

## Imaging archive MeasurementSets with WSClean

`almasim image compute-parameters` and `almasim image image-from-ms` turn a
folder of calibrated MeasurementSets into one WSClean image per science
spectral window and target field. They follow the same contract as the unpack
and calibrate stages: every task leaves a marker and a failed task never stops
the batch. A rerun redoes every task; with `--skip-done` it resumes from the
markers.

```bash
# 1. one CSV row per (MS, science spectral window, target field)
almasim image compute-parameters /data/ms-calibrated imaging_parameters.csv

# 2. image them on Slurm, 10 cores per WSClean, 8 workers
almasim image image-from-ms imaging_parameters.csv /data/images \
  --wsclean-bin /opt/spack/.../bin/wsclean \
  --num-cores 10 --max-cores-per-node 95 \
  --slurm-queue normal --slurm-workers 8 --slurm-walltime 1-00:00:00 \
  --task-timeout 7200
```

**compute-parameters** reads each MS (`--pattern`, default `*.cal`, matched in
the members' `calibrated/` folders when the folder is a delivery tree's root) with
python-casacore and writes the WSClean geometry of each spectral window:
field of view (the primary beam's half-power width for the smallest dish),
synthesized beam and reference frequency, with the window's name
(`spectral_window_name`). It writes one row per spectral window and field, and only for (window, field) pairs that hold visibilities:
an ALMA MS lists every correlator window, WVR ones included, but after
`split` only the science windows have rows. By default the fields are those
observed with the `OBSERVE_TARGET` intent, recorded in `target_field_ids`, so
imaging leaves the calibrator scans out. `--intent` selects other fields (for
example `CALIBRATE_PHASE#ON_SOURCE`); `--all-spws` lists every field,
calibrators included. An MS whose `<ms>.done` calibration marker is missing is
skipped when the folder holds such markers, and an MS that cannot be read is
listed in `<csv>.failed.tsv` while the scan continues (`--fail-fast` aborts
instead).

**image-from-ms** runs one task per CSV row, each in its own subprocess on
a worker. A task is several WSClean runs: the continuum's two passes, the
cube and its line-mask pass with `--cube`, and the images of each
self-calibration round. Its marker lists them all (`commands`), and so does
the `HISTORY` of its images. It writes to `<output>/<ms stem>/SPW-<n>_FIELD-<f>/wsclean-*.fits`
(`SPW-<n>/` for a row without a single field). When `<output>` is the root of
an ALMA delivery tree (it holds `ous_index.csv`), the task goes into the
member folder of the MS's execution block instead,
`<member>/images/<ms stem>/SPW-<n>_FIELD-<f>/`, and an MS the index does not
list keeps `<output>/<ms stem>/...`
([The delivery tree](downloads.md#the-delivery-tree)). Next to that directory it
leaves:

| file | meaning |
|---|---|
| `<task>.done` | finished; JSON with the images written, the WSClean command(s) and the run time |
| `<task>.failed` | failed; JSON with the error (exit code, the `what():` line of a crash, a timeout, a missing binary, or "exited 0 but wrote no image") and the log path |
| `<task>.log` | the full WSClean output, written live on the shared filesystem: `tail -f` it from the submit node |

A rerun redoes every task (`--overwrite-outputs`, the default). With
`--skip-done`, tasks with a `.done` marker are skipped and everything else is
retried, which resumes an interrupted run, and `--skip-existing` also
accepts the `wsclean-image.fits` of a continuum-only task that has no marker
(and writes its marker). Failed tasks are listed at the end and the command exits 1 once every
task has been attempted; `--fail-fast` stops at the first failure instead. If
a worker dies with its task (walltime, node failure), the driver writes the
`.failed` marker itself, so the accounting stays complete: the work remaining
is always *CSV rows − `.done` markers*.

By default each task first extracts its spectral window and target fields
into a per-task MS on the worker and images that with `-no-reorder`
(`--single-window-ms`): WSClean 3.7's reordering crashes on multi-window ALMA
sets. `--no-single-window-ms` images the original MS with `-spws`/`-field`
instead. Each WSClean gets `-j <num-cores>`, `-field <target_field_ids>` when
the CSV has that column, and `-mem` set to its share of the node
(`--task-memory-gb` gives an absolute `-abs-mem` limit instead). It runs with
`OPENBLAS_NUM_THREADS=1`, since WSClean refuses to start otherwise when linked
against a threaded OpenBLAS. `--backend sync` runs the tasks one at a time in
the current process, which is handy for a smoke test on one MS.

- `--max-weight` (10000; 0 keeps every row) leaves the rows whose `WEIGHT`
  is above it out of the single-window MS: rows the pipeline flagged and
  that were never flagged again carry weights of 1e5 and more. The task log
  gives the share dropped.
- `--task-retries` (3) runs again a WSClean that died by a signal; any other
  failure fails the task at once.
- `--scratch-dir` holds WSClean's reordered visibilities, in a folder per
  task removed when it ends; by default they go in the task's own folder.
- `--update-model` (off) has WSClean write the clean model into the MS's
  `MODEL_DATA` (`-update-model-required`).

**The image grid.** For a row without a delivered image, the image side is
the field of view times `--fov-fraction` (1.5), the cell is the synthesized
beam over `--beam-sampling` (8), and every image is at least
`--min-beams-across` (32) beams wide (0: no minimum).

**Clean parameters.** WSClean cleans Stokes I (`-pol I`) with `-mgain 0.85`
and writes the PSF (`-make-psf`). The weighting is Briggs 0.5 and `-niter`
100000 for a row without a delivered image. `--auto-mask` (3) cleans to that
many sigma everywhere, then inside the mask it found down to
`--auto-threshold` (1 sigma); the mask level must be above the threshold,
and 0 turns either off. `--multiscale` (off) cleans with WSClean's
multi-scale algorithm.

**The continuum's two passes.** With `--continuum-restart` (the default,
with `--single-window-ms`) the continuum is cleaned twice. The first pass
writes its model into the task's copy of the MS (`MODEL_DATA`); the second
(`-continue`) starts from the true residual and builds its mask at the true
noise, so the parts of a bright source the first mask missed, built while
the source's sidelobes inflated the noise, are cleaned too. The windows'
self-calibration images and the aggregate continuum are cleaned the same
way.

### Imaging on the grid of the pipeline's images

`compute-parameters` derives each window's grid from the MeasurementSet. The
images the ALMA pipeline delivered carry the grid tclean imaged them on.
`image fetch-headers` saves each delivered image's header and writes its
imaging parameters beside it, inside the image's own member, so that
`image-from-ms` makes images on the delivered ones' grid:

```bash
# 1. a header and a parameter CSV per delivered image, in its member's folder
almasim image fetch-headers /data/deliveries

# 2. image from them: the tree stands for the parameter CSV
almasim image image-from-ms /data/deliveries /data/deliveries --by-member --cube
```

The delivery tree is the only folder to name. Each image of a member's
`product/` folder gets two files in the member's `images/headers/` folder,
next to the images ALMASim makes:

```text
<member>/product/<image>.pbcor.fits            the pipeline's image
<member>/images/headers/<image>.pbcor.fits.hdr its FITS header
<member>/images/headers/<image>.pbcor.fits.csv its imaging parameters
```

**fetch-headers** finds, for each row `compute-parameters` would write, the
member's `mfs` and `cube` science images of that window (`--kinds`). With
`--kinds mfs,cube,cont` it also saves the header of the image of the field's
windows together (`...spw25_27_29_31.cont...`): an aggregate continuum is
cleaned to its limits and restored with its beam (`--header-beam`, the
default). It
needs the delivery tree's `ous_index.csv`, which names each MS's member
(`--ous-index`, or the one at `--delivery-root`, or the nearest above the
MSs). The images are those in the member's `product/` folder (`--source
local`), those of the archive (`archive`), or the archive's where the folder
has none (`auto`, the default). Only the header is read, a 2880-byte block at
a time up to its `END` card, a few tens of kilobytes of a cube of gigabytes.
The archive is asked once per member for its list of images.

- An image is of a window when its name lists it (`spw25`, or
  `spw13_15_17_19` for an image of several windows), and of a field when its
  `OBJECT` card is the field's name: the file name truncates long names. An
  archive image is matched on its name alone, since its header is not on disk.
- The images carry one numbering of the member's windows, and the execution
  blocks of a member can number the same windows differently (a window that
  is 17 in four blocks and 16 in three). A window is therefore matched to
  the images through its name (`spectral_window_name`, compared without
  leading or trailing `#`): the numbering is that of the member's execution
  block, among the MSs of the member in the same folder, under which the
  most windows have an image, and of several the earliest's. A block that
  numbers its windows its own way has its rows in the same images' CSVs,
  with its own `spectral_window_id`; a window without a name keeps its own
  number.
- Of several images of one window and field, the self-calibrated one
  (`.selfcal.`) is taken before the `.regcal.` one, and a Stokes I image
  before any other. Its data are self-calibrated: `--alma-selfcal` (on by
  default with `--by-member`) images from data self-calibrated as they were
  ([the pipeline's self-calibration](#the-alma-pipelines-self-calibration)).
- An image's CSV has one row per (MS, window, field) the image is of: an
  image of a member with three execution blocks has three rows, and an image
  of several windows a row for each. A row holds the columns of
  `compute-parameters`, those of the header, the MS-derived size and cell
  (`ms_n_pixels`, `ms_cell_arcsec`), and in `image_check` where the image's
  size or cell is more than 2 % from them.
- A header already saved is not read again (`--overwrite` reads it again),
  and a rerun skips an MS its member's CSVs already list (`--no-resume`
  writes its rows again).
- A row with no image, or an MS that cannot be read, is listed in
  `headers.failed.tsv` at the tree's root and the command exits 1 after the
  scan (`--fail-fast` stops at the first unreadable MS instead).
- `--output <folder>` writes to `<folder>/<member>/` instead of the members'
  own folders. MSs outside a delivery tree need it.
- `--include` and `--exclude` (globs, repeatable) pick or drop image files
  by name, such as `--include '*_sci.*.pbcor.fits'`.

**image-from-ms** given a folder in place of a parameter CSV reads the
per-image CSVs under it: every member's in a delivery tree, one member's in
a member folder, or those of an `--output` folder. Each (MS, window, field)
takes the row of its cube image, or of its `mfs` image when the member has no
cube. `pb-correct` reads a folder the same way.

A cube's row carries the clean limits tclean gave one channel of the cube,
whose threshold is tens of times the continuum's. The row therefore also
holds the limits of the window's `mfs` image, as `continuum_niter`,
`continuum_threshold_jy`, `continuum_weighting` and `continuum_robust`. The
continuum image is cleaned to those and the cube to the `image_*` ones. A
window with no `mfs` image has them empty, and its continuum image takes the
`image_*` limits. A parameter CSV may carry the `continuum_*` columns too.

**parse-headers** reads the saved headers again and rewrites the image
columns and the check of each CSV, without opening an MS or the archive:
`almasim image parse-headers /data/deliveries`. It serves after a change of
`--fov-fraction`, `--beam-sampling` or `--min-beams-across`, which set the
MS-derived size and cell the check compares with.

| column | from | `image-from-ms` uses it as |
|---|---|---|
| `image_n_pixels` | `NAXIS1`, `NAXIS2` (the longer side) | `-size` |
| `image_cell_arcsec` | `CDELT2` | `-scale` |
| `image_weighting`, `image_robust` | tclean's `weighting`, `robust` | `-weight` |
| `image_niter` | tclean's `niter` | `-niter` |
| `image_threshold_jy` | tclean's `threshold` | `-abs-threshold` |
| `continuum_weighting`, `continuum_robust` | the `mfs` image's `weighting`, `robust` | `-weight` of the continuum image |
| `continuum_niter` | the `mfs` image's `niter` | `-niter` of the continuum image |
| `continuum_threshold_jy` | the `mfs` image's `threshold` | `-abs-threshold` of the continuum image |
| `image_bmaj_arcsec`, `image_bmin_arcsec`, `image_bpa_deg` | `BMAJ`, `BMIN`, `BPA` | `-beam-shape`, with `--header-beam` |
| `continuum_bmaj_arcsec`, `continuum_bmin_arcsec`, `continuum_bpa_deg` | the `mfs` image's `BMAJ`, `BMIN`, `BPA` | `-beam-shape` of the continuum image, with `--header-beam` |
| `aggregate_niter`, `aggregate_threshold_jy` | the `cont` image's `niter` and `threshold` | `-niter` and `-abs-threshold` of the aggregate continuum image |
| `aggregate_bmaj_arcsec`, `aggregate_bmin_arcsec`, `aggregate_bpa_deg` | the `cont` image's `BMAJ`, `BMIN`, `BPA` | `-beam-shape` of the aggregate continuum image, with `--header-beam` |
| `phasecenter_ra_deg`, `phasecenter_dec_deg` | tclean's `phasecenter` (the `CRVAL` cards without one) | `-shift` |
| `ms_phasecenter_ra_deg`, `ms_phasecenter_dec_deg` | the field's `PHASE_DIR` in the MS | `-shift` |
| `image_n_channels`, `image_specmode` | `NAXIS3`, tclean's `specmode` | `-channels-out` of a cube |
| `image_start_frequency_hz`, `image_channel_width_hz`, `image_spectral_frame` | the first channel's frequency, `CDELT3`, `SPECSYS` | the cube's channels, with `--header-channels` |
| `image_rest_frequency_hz` | `RESTFRQ` | the `RESTFRQ` of the task's images |

**The delivered beam.** WSClean restores an image with the Gaussian it fits
to its own PSF, which differs from tclean's by a few percent, and with it
the flux per beam of everything that was cleaned. `--header-beam` (the
default; `--fitted-beam` keeps WSClean's) restores with the delivered image's
beam instead (WSClean `-beam-shape`), so the two
images compare pixel by pixel: a cube with its cube's beam, a window's
continuum with its `mfs` image's, and an aggregate continuum with that of
the image of the windows together (its windows' first `mfs` beam where the
member has no such image, or its header was not fetched). A row without a
beam keeps the fitted one: a cube tclean restored with a beam per channel
has no `BMAJ` card. A cube's single beam restores every channel.

The other `image_*` columns (`image_stokes`, `image_deconvolver`,
`image_imsize`, `image_cell`, `image_phasecenter`, `image_threshold`,
`image_reference_frequency`) record tclean's values and the header's spectral
axis; `image-from-ms` does not read them.

**image-from-ms** takes each of these columns in place of the MS-derived
value where the row has it, and the MS-derived value where it is empty, so a
window with no delivered image is imaged as from a `compute-parameters` CSV:

- **Weighting.** tclean's `briggs` and `briggsbwtaper` are WSClean's
  `briggs <robust>`; `natural` and `uniform` are WSClean's own. Any other
  scheme images with `briggs 0.5`.
- **Iterations.** An image the pipeline found nothing to clean in has
  `niter = 0`. That is not a limit on the clean, so `-niter` is then 100000,
  as it is without a header.
- **Phase centre.** `-shift` is added when the image's centre is more than
  1 arcsec from the field's in the MS (a mosaic, an offset centre). A moving
  target's image (`phasecenter = 'TRACKFIELD'`) has no fixed centre and is
  not shifted.
- **Cube channels.** tclean regrids a window to LSRK, so its cube often has a
  few channels fewer than the window; WSClean images the window's own
  channels. The cube takes tclean's channel averaging, not its count: the
  window's channels over the whole number of them per tclean channel (a
  1917-channel cube of a 1920-channel window gives 1920; a 958-channel one
  gives 960). This replaces `--spectral-sampling` and
  `--velocity-resolution`; `--max-cube-gb` caps the count as it does
  without a header.
- **The delivered channels.** With `--by-member` and `--cube`,
  `--header-channels` (the default) makes each cube on the channels of its
  delivered cube:
  the execution blocks are regridded onto the delivered cube's first channel,
  channel width and count (its LSRK axis), so channel *n* of the cube is
  channel *n* of the delivered one, whatever `--spectral-sampling` and
  `--max-cube-gb` say. A delivered channel the execution blocks do not all
  cover, edge to edge, is left out, and the task's log names the channels
  made. A row whose cube is not in LSRK, or whose header lacks the frequency
  axis, takes the window's own channels, as `--window-channels` does for
  every row. So does a window whose delivered channels are narrower than the
  execution blocks' own (`mstransform` does not regrid onto narrower
  channels) or lie outside where the blocks overlap, and the task's log says
  so.

`--fov-fraction`, `--beam-sampling` and `--min-beams-across` do not change a
row that has `image_n_pixels` and `image_cell_arcsec`.

### Cubes, self-calibration and primary-beam correction

`image-from-ms` makes the continuum image of every window by default. Other
products are opt-in; [`almasim image image-from-ms`](cli.md#almasim-image-image-from-ms)
lists every option.

- `--cube` also images each window as a spectral cube
  (`wsclean-cube-<product>.fits`). The channel count follows
  `--spectral-sampling`, `--velocity-resolution` and `--max-cube-gb`;
  `--plan-only` prints the channel plan and the projected volume without
  imaging. `--cube-products` chooses which of image, residual, psf, model and
  dirty to keep (`image` is always among them; without `dirty` WSClean gets
  `-no-dirty`). `--cube-remove` and `--cube-compress` free the space of the
  cubes a run does not need ([below](#removing-and-compressing-cubes)). The
  cube run lets WSClean reorder the visibilities, which
  keeps three files open per channel; `almasim` raises its soft open-file
  limit to the hard one at start-up, and every job it submits inherits that.
  WSClean writes one image per channel: they are stacked into one cube per
  product on a regular frequency axis and removed, with WSClean's own
  `wsclean-cube-MFS-*` images. A cube carries a CASA-style `BEAMS` table, one
  beam per channel (`CASAMBM = T`), and the middle channel's beam in its
  primary header. `--join-channels` (off) finds the clean components on the
  sum of the channels. `--no-continuum --cube` adds cubes beside continuum
  images already made.
- `--cube-line-mask` (the default, with `--cube` and `--single-window-ms`)
  cleans the cube a second time inside a mask made from the first pass. A
  channel's own `-auto-mask` sees that channel alone, so the faint parts of
  a line, under 3 sigma in every channel and clear in their sum, are left by
  the first pass. The channel images are summed, and the mask is made
  of the islands of the sum above 3 times its robust noise (1.4826 × MAD)
  that hold a line: a pixel where the sum is above 5 sigma, or one above 5
  sigma of its own channel in at least three channels (in every channel, for
  a cube of fewer). The islands without one are the noise peaks of the sum,
  thousands of pixels over a wide window, and are left out. The mask is grown
  by one beam and written as `wsclean-cube-linemask.fits`. The second pass
  (`-continue`, with `-fits-mask` in place of `-auto-mask`) cleans inside it
  from the first pass's model, to the same threshold; a channel model with
  no data (NaN) is zeroed first. The task log gives the mask's pixel count,
  or says that no line is found and the cube has one pass. It takes
  about twice the cube's time; `--no-cube-line-mask` leaves it out.
- `--uv-contsub` subtracts the continuum from the visibilities before
  imaging, as CASA `uvcontsub` does: ALMASim's own fit, on the task's copy of
  the MS, with python-casacore and no CASA. It is on by default for every
  cube made from single-window copies; `--no-uv-contsub` keeps the continuum
  in the cube. It finds the line channels on the source spectrum (every
  row's visibilities averaged per channel): a polynomial is fitted, its
  residual smoothed over 1, 4, 16 and 64 channels, a channel above 3 sigma
  at any of those widths is line, and each line is widened by 1 % of the
  channels (at least 2). Each visibility then gets a polynomial of order
  `--contsub-order` over the other channels. The fit is written to the copy
  as `CONTINUUM_DATA` and the data minus it as `LINE_DATA`: the continuum
  image is made from the first and the cube from the second. The task log's
  "lines in channels" lists the line channels. Where fewer than a fifth of
  the usable channels are line-free nothing is subtracted: the cube keeps
  its continuum, and the log says "continuum NOT subtracted".
- `--contsub` subtracts the continuum in the image plane instead: a
  polynomial per pixel of the cube, with 3 sigma clipping, written as
  `wsclean-cube-image.contsub.fits` beside the cube. It does not go with
  `--uv-contsub`.
- `--line-channels 0~34;129~203` gives the fit of `--uv-contsub` its line
  channels, as ranges of the window's channels (`none`: no line): every other
  usable channel is line-free and no line is searched for, on the spectrum or
  in `cont.dat`. It needs `--uv-contsub` and does not go with
  `--pipeline-line-free`. It applies to every task of the run. With the ranges a task
  log's "lines in channels" lists, a second MS of a window (a simulation of
  it) gets the fit the first one had.
- `--pipeline-line-free` (off by default; it needs `--uv-contsub`,
  `--selfcal` or `--aggregate-continuum`) takes as the line-free channels
  of `--uv-contsub` and `--selfcal` the usable channels the ALMA pipeline's
  `cont.dat` calls continuum, whatever ALMASim's own search finds: they are
  the channels the archive's continuum image and continuum subtraction use,
  so the continuum has the archive's bandwidth and noise. The `cont.dat` comes from the
  member folder's `calibration/*auxproducts.tgz`, read without extracting
  it; the member is the execution block's in the `ous_index.csv`
  (`--ous-index`, by default the one nearest above the MS). Its spectral
  window ids are the pipeline MS's, which can differ from a split MS's, so
  the window is matched by field name and by the largest overlap in
  frequency, among the blocks with at least half their ranges inside the
  window (a neighbouring window can touch its edge). The MS's channel
  frequencies are converted to `cont.dat`'s frame (LSRK) at the field's
  direction and the median time of its rows. A window marked `ALL` is all
  continuum and one marked `NONE` all line. The task log says how many line
  channels `cont.dat` gives, and its "lines in channels" lists them. A
  window they leave with too few line-free channels (under a fifth of its
  usable ones) keeps its continuum. When `cont.dat` cannot be used (no index, member, tarball,
  `cont.dat` or matching window) the log says why and the task goes on with
  ALMASim's own line channels.
- `--selfcal` self-calibrates each window with CASA `gaincal` before imaging
  (its own solutions; `--alma-selfcal` applies the ALMA pipeline's instead,
  [below](#the-alma-pipelines-self-calibration)),
  one round per solution interval (e.g. `inf,30s,ap:inf`: two phase rounds,
  then an amplitude-and-phase one, which needs a phase round before it). A
  round is kept only if the continuum S/N rises, and a window whose first
  image is under `--selfcal-min-snr` (20) is not self-calibrated. It needs
  the continuum and `--single-window-ms`; CASA logs to `casa-selfcal.log` in
  the task folder. With `--noise-products` (the default) it also keeps what
  self-calibration removed, `wsclean[-cube]-selfcal-correction.fits`, the
  residual with it added back, `wsclean[-cube]-residual-total.fits`, and the
  gain tables kept, `selfcal_gains/phase.cal` and `amplitude.cal`, each with
  a `.csv` copy.
- `--pbcor` writes the primary beam (`wsclean[-cube]-pb.fits`, CASA's ALMA
  Airy model) and the corrected images (`wsclean[-cube]-image.pbcor.fits`).
  The beam is the Airy pattern of a 10.7 m aperture with a 0.75 m blockage
  for the 12 m dishes, and of 6.25 m and 0.75 m for the 7 m ones (the dish
  is read from the row's field of view), computed at each channel's
  frequency and centred on the image's reference pixel. The continuum image
  of several windows together gets the mean of the beams of its output
  channels (see "The primary beam" under the continuum of the windows
  together). The corrected image is blank where the response is under 0.2,
  and its header names the model, the dish and the cut (`PBMODEL`, `PBDISH`,
  `PBCUTOFF`).
  `almasim image pb-correct` adds them to an existing run (`--cutoff` sets
  the cut): it corrects the tasks that have a `.done` marker and exits 1
  when one fails or none was corrected.

### One continuum image of all the windows

A task images one window, so a field observed in four windows has four
continuum images. `--aggregate-continuum` adds one task per field that
images the continuum of all its windows together, as the ALMA pipeline's
aggregate continuum does:

```bash
almasim image image-from-ms imaging_parameters.csv /data/deliveries --by-member --aggregate-continuum
```

The task writes to `CONT[_<field>]` beside the windows' folders
(`<member>/images/CONT_<field>/` beside `<member>/images/SPW-<n>_<field>/`
with `--by-member`, `<ms>/CONT_FIELD-<id>/` beside `<ms>/SPW-<n>_FIELD-<id>/`
for one execution block), with the products' names of a window task
(`wsclean-image.fits`, `wsclean-residual.fits`, `wsclean-model.fits`,
`wsclean-psf.fits`, and with `--pbcor` `wsclean-pb.fits` and
`wsclean-image.pbcor.fits`) and its own `CONT[_<field>].done`, `.failed` and
`.log`. With more than one output channel it also writes the image, the
model, the residual and the spectral index at the middle of the band
(`wsclean-image.tt0.fits`, with `--pbcor` `wsclean-image.tt0.pbcor.fits`
and `wsclean-pb.tt0.fits`, `wsclean-model.tt0.fits`,
`wsclean-residual.tt0.fits` and `wsclean-alpha.fits`; see "The middle of the
band" below). A field with a single window gets none: that window's image
is its continuum.

Rows of the CSV that share an `aggregate_group` value are imaged together
whatever MS each is of, in `CONT_<group>` directly under the output folder:
windows that are one MS each, as a round trip simulates them. With
`--aggregate-only` the run makes those images alone, not each window's own.

- **The data.** The task builds each window's single-window MS as the
  window's own task does (with `--by-member`, from all the execution
  blocks), and removes them when it ends. With `--selfcal` each window is
  self-calibrated on its own continuum first. Each window's continuum is
  then fitted to its visibilities over its line-free channels (a polynomial
  of order `--contsub-order` per visibility, the fit `--uv-contsub` makes
  for a window's cube; with `--pipeline-line-free` over the channels the
  pipeline's `cont.dat` calls continuum), and the image is made from the fitted
  continua over the line-free channels alone: the line channels of each
  window's fit are flagged in its MS. The windows' lines stay out of the
  image, and each window weighs in it by its line-free bandwidth, as in the
  ALMA pipeline's continuum image: the fit carried across a line holds
  nothing the line-free channels do not, so a window half filled by lines
  counts for half its bandwidth. A window with too few
  line-free channels for the fit is left out, and the log names it. A row's
  `line_channels` column (as `--line-channels`) gives its window's fit its
  line channels, here and in the window's own task; a row without one takes
  the run's.
  `--aggregate-all-channels` images every channel of every window instead,
  lines included, as a window's own continuum image without `--uv-contsub`
  is.
- **The image.** WSClean takes all the MSs in one run. It makes one output
  channel per window (`-channels-out`, split in the middle of the gaps
  between the windows with `-channel-division-frequencies`; windows that
  overlap share a channel), finds the clean components on their sum
  (`-join-channels`) and fits each with a two-term polynomial over
  frequency (`-fit-spectral-pol 2`), so a source's spectral slope across
  the windows does not stay in the residual. The image WSClean makes of all
  the channels together is kept; the per-channel ones are removed.
- **The frequency.** The image is the average of the output channels'
  images, each weighted by its imaging weight, so its flux is the source's
  at the weighted mean of the channels' frequencies: `EFFFREQ` (Hz) in the
  header of every product, and "effective frequency of the image" in the
  log. The frequency axis (`CRVAL3`, `CDELT3`) is the middle and the width
  of the band the windows span. The two differ when the windows weigh
  unequally, as when `cont.dat` leaves one window a few line-free channels
  and another nearly all of its own. With an effective frequency 5% above
  the middle of the band, a source with a spectral index of 2 is 10%
  brighter in this image than at the middle of the band. This image is the
  counterpart of the ALMA pipeline's single-term continuum image
  (`...cont.I.pbcor.fits`), whose flux is at the weighted mean frequency of
  its own channels.
- **The primary beam.** Each output channel's image is the sky times the
  primary beam at that channel's frequency, and the image is their average
  by the channels' imaging weights: it is the sky times the mean of those
  beams by those weights. `--pbcor` divides it by that mean
  (`wsclean-pb.fits`, whose `PBNFREQ` is the number of frequencies), and the
  log gives the mean beam's width. The header of every averaged product
  lists the channels, `CHFRQ001` (Hz) and `CHWGT001` onwards, so
  `primary_beam_correct` finds them in the image itself. The mean beam is
  the beam near the effective frequency, not the one at the middle of the
  band: with an effective frequency 5% above the middle of the band, the
  beam at the middle is 2% above the image's at half of its half-power
  radius and 8% at the half-power radius, and a source there would come out
  that much too faint.
- **The middle of the band.** The ALMA pipeline images a continuum with two
  terms when its windows span more than 0.1 of their middle frequency, and
  delivers the image at the middle of the band (`tt0`) in place of the
  single-term one. The log's "fractional bandwidth" line says which of the
  two it makes of this band. The task writes the two-term products whenever
  it has more than one output channel, from the channels' models and
  residuals:
  - Each clean component carries its two-term polynomial over frequency,
    and each output channel's model image is that polynomial at the
    channel's frequency. A two-term polynomial through the channels'
    models, pixel by pixel, is therefore the model's spectrum, and
    `wsclean-model.tt0.fits` is its value at `CRVAL3`.
  - Each output channel has a residual image, and the averaged residual is
    their mean by the channels' imaging weights. The two-term polynomial
    through the channels' residuals, fitted with those weights, is the
    spectrum of what was not cleaned, and `wsclean-residual.tt0.fits` is
    its value at `CRVAL3`.
  - `wsclean-image.tt0.fits` is the two together, the model convolved with
    the restoring beam plus the residual: the averaged image with the
    differences of the two models and of the two residuals added.
    `--pbcor` writes `wsclean-image.tt0.pbcor.fits` and its beam,
    `wsclean-pb.tt0.fits`: the primary beam at `CRVAL3`. A fit through the
    channels, each under the beam of its own frequency, read off at the
    middle of the band is the sky under the beam there, to the first order
    of the beam's change over the band.
  - `wsclean-alpha.fits` is the spectral index at the middle of the band:
    the slope of the image (the model's, convolved with the restoring
    beam, plus the residual's) over the image. It is blank where the image
    is below 5 times the noise of its residual (`ALPHASNR` in its header),
    where it would be the ratio of two noisy numbers. With two to four
    windows it is reliable on bright emission only. It is the index of the
    image before the primary-beam correction: away from the pointing centre
    it includes the beam's own index, -1.5 at the half-power radius.

  These are the counterparts of the ALMA pipeline's two-term products
  (`...cont.I.tt0.pbcor.fits`, `...alpha.fits`): compare a `tt0` image with
  `wsclean-image.tt0.fits`, and a single-term one with `wsclean-image.fits`.
  Their `EFFFREQ` is `CRVAL3`.

  The noise of the products at the middle of the band is the fit's there.
  The averaged image has the least noise the channels allow, at their
  weighted mean frequency; a fit read off elsewhere adds the uncertainty of
  its slope times the distance, so the noise is
  `sqrt(1 + d**2 / s**2)` times the averaged image's, with `d` the distance
  of `CRVAL3` from the weighted mean frequency and `s` the weighted spread
  of the channels' frequencies. It is the averaged image's where the
  windows weigh evenly about the middle of the band, and well above it
  where the sensitive windows sit to one side. The log's "image at the
  middle of the band" line gives it ("noise 1.112 of the averaged
  image's"), with the cleaned flux there as a fraction of the averaged
  model's. A task with one output channel has no spectrum to evaluate and
  writes none of these products.
- **The grid.** The finest cell of the windows', and as many pixels as the
  widest of their images needs on it.
- **The clean limits.** The threshold and iteration limit of the delivered
  image of the windows together, which is deeper than any one window's; the
  first window's own where the member has no such image, or its header was
  not fetched.
- **The beam.** The Gaussian WSClean fits to the joint PSF, or with
  `--header-beam` the beam of the delivered image of the windows together
  (`image fetch-headers --kinds mfs,cube,cont`).
- **The header.** `SPW` is left out (the image is of several windows); the
  `HISTORY` names the windows imaged and any left out; `EFFFREQ` is the
  frequency the image's flux refers to (the weighted mean of the channels'
  in the averaged products, the middle of the band in the `tt0` and `alpha`
  ones); `CHFRQ001`, `CHWGT001` onwards are the output channels the averaged
  products are the average of.

`--aggregate-continuum` needs the continuum (not `--no-continuum`) and
`--single-window-ms`. `clean-quality` assesses a `CONT` folder like any
task's: its `quality.json` and its row of `clean-quality.csv` hold the
continuum statistics. `pb-correct` and the noise commands work on the
windows' tasks and do not read the `CONT` folders; `--pbcor` corrects the
aggregate image in its own task.

### Imaging a member from all its execution blocks

`--by-member` images each member OUS as ALMA does, from every execution block
ALMA calibrated for it, in one task per window and field:

```bash
almasim image image-from-ms imaging_parameters.csv /data/images --by-member --cube
```

The CSV must hold the rows of all the member's execution blocks.
The members come from the delivery tree's `ous_index.csv` (`--ous-index`, by
default the one nearest above the MSs; see
[The delivery tree](downloads.md#the-delivery-tree)). Only a complete member is
imaged: every execution block ALMA calibrated for it (`alma_calibrated`) has a
calibrated MS and rows in the CSV. Every other member is listed with the
execution blocks it lacks. The windows of different execution blocks are
matched by name (`spectral_window_name`): each EB numbers its windows its own
way. The names are compared without leading or trailing `#`, which some EBs of
one member add to the same window's name and others do not. Fields are matched by name too. A mosaic, whose pointings share one name,
is listed and left out.

A member task writes to `<output>/member.<uid>/SPW-<n>_<field>/`, where
`<n>` is the window's id in the earliest execution block. With the delivery
tree's root as `<output>` it writes into the member's own folder,
`<member>/images/SPW-<n>_<field>/`:

```bash
almasim image image-from-ms imaging_parameters.csv /data/deliveries --by-member --cube
```

`pb-correct`, `clean-quality` and the noise commands given the same root find
the tasks there. Its single-window
MS combines all the execution blocks (`build_member_window_ms`). The window
and field of each block are extracted as for any task. CASA `mstransform` then
regrids each copy onto one LSRK channel grid, and CASA `concat` joins them
into one MS of one window and one field. The execution blocks' channels are
topocentric, so one window starts a few MHz apart from one day to the next:
channel *n* of one block is not channel *n* of another. `mstransform`
regrids only onto channels a block covers over its whole time range, so the
grid is where all the blocks' windows overlap in LSRK, a channel in from each
end, with the widest block's channel width (with `--header-channels`, the
delivered cube's channels instead; see
[the delivered channels](#imaging-on-the-grid-of-the-pipelines-images)). It has a few channels fewer than
one block's window, and every channel holds every block. A cube keeps the
planned number of native channels per cube channel, so its `-channels-out`
follows the grid. The task's log gives the grid, the cube's channel count and
each block's own LSRK start. The cell and image size follow the longest
baseline of the member's execution blocks. Self-calibration, continuum
subtraction, the cube and the primary-beam correction then run on the
combined MS as on any other. The regridding needs CASA and its runtime data
(`--casa-data-root`).

### The ALMA pipeline's self-calibration

The ALMA imaging pipeline self-calibrates a bright target (`hif_selfcal`) and
delivers the images made from the self-calibrated data (`.selfcal.` in their
names). The delivery holds the execution blocks' calibration tables
(`calibration/*.caltables.tgz`) but not the self-calibration's gain tables, and
ALMA's restore script rebuilds the calibrated data without them. Its record is
the member's `log/*casa_commands.log`: every CASA call the pipeline made, with
the parameters it computed (thresholds, solution intervals, reference
antennas), and which rounds it kept, since a rejected round is followed by
the restore of its flags and no `applycal`.

`image alma-selfcal` replays those calls on the member's calibrated MSs and
keeps the tables the pipeline applied to its targets:

```bash
# 1. replay each self-calibrated member of the tree
almasim image alma-selfcal /data/deliveries --casa-data-root /data/casa-data

# 2. image the members from their self-calibrated execution blocks
#    (--alma-selfcal, --uv-contsub, --header-beam and --header-channels are the defaults)
almasim image image-from-ms /data/deliveries /data/deliveries --by-member --cube
```

The replay follows the pipeline:

1. `hif_mstransform`: each execution block's targets at full resolution, from
   the calibrated MS's `DATA` (the pipeline's `CORRECTED_DATA`).
2. `hifa_flagtargets`: the commands of each block's target flagging template,
   which the member's weblog keeps (`<eb>.flagtargetstemplate.txt`).
3. `hif_selfcal`: the line channels flagged, a channel-averaged copy of each
   block's targets in a folder of its own, and on it every round's `tclean`,
   `gaincal` and `applycal` with the pipeline's arguments (`tclean` runs
   serially; an argument this CASA does not take is left out, and the log
   names it; a copy of an image product the serial `tclean` does not write,
   such as `.gridwt`, is skipped). The pipeline's final application of the tables to its
   full-resolution data, through a calibration library the delivery does not
   hold, ends the replay: the last `applycal` of each block and field before
   it says which tables were applied, and how.

Each member's replay is in its `images/alma-selfcal/` folder (`--output
<folder>` writes `<folder>/member.<uid>/alma-selfcal/` instead): the gain
tables, `apply.json` (each block's tables, `interp`, `spwmap` and `applymode`
per field) and `alma-selfcal.log`. A member already replayed is skipped
(`--overwrite` replays it again), and one whose log has no `hif_selfcal`
stage has nothing to replay. A block the pipeline did not apply tables to is
listed in `apply.json`'s `not_applied`. `--member` (repeatable) replays only
the members named. A member that lacks a calibrated MS of one of its
execution blocks is skipped. A replay may take `--timeout` seconds (86400)
and works in `alma-selfcal/work`, removed when it ends unless `--keep-work`.
The CASA runtime data are in `--casa-data-root` (by default `.casa-data`
under `--output` or the tree's root, downloaded once). The command exits 1
when a member's replay fails; the others still run.

With `--by-member`, `image-from-ms` applies a member's tables
(`--alma-selfcal`, the default; `--no-alma-selfcal` leaves them out)
to each block's window, once the window is extracted and before it is
regridded: `applycal` with each table's `spwmap` taken to the extracted window
(a table solved over the windows together maps every window to the one it was
solved in; a `spwmap` given as one flat list maps the windows of every table).
The task's log says which blocks were self-calibrated. A member
without a replay is imaged from its calibrated data, and `image-from-ms`
names it.

### A member's round trip

`almasim image round-trip` takes each imaged window of a member back through
the simulator: it observes the window's clean model and images the simulated
visibilities as the real ones were. The real and the simulated image then differ
only by what the simulation does not reproduce.

```bash
almasim image round-trip <member>/images/uvcontsub-alma-beam <member>/images/simulated \
  --headers <member>/images/headers --member uid://A001/X3621/X1f5d \
  --metadata metadata.csv --noise-model alma --noise-without calibration
```

`REAL` holds the member's `SPW-<n>_<field>` task folders, as
`image-from-ms --by-member --cube --uv-contsub` leaves them (directly, or in
`member.<uid>/` under it). A window is taken when its task ended (`.done`) and
left the cube's clean model; where both places hold a folder of the same name,
the one that was imaged is the window. For each one, in `OUTPUT/SPW-<n>_<field>/`:

1. *The sky model*, `<stem>.skymodel.fits`: the cube's clean model, which holds
   the lines, plus the continuum image's clean model in every channel, in
   Jy/pixel. It is the sky as the antennas saw it, under the primary beam.
   A clean stops at its threshold, so the cube's model holds less line flux
   than the restored cube shows; the rest is in the residual. The sky model
   takes it too (`--sky-residual`, the default): the cube's residual inside
   its line mask, divided by the restoring beam's area in pixels, in the
   channels where that residual, summed inside the mask, is above 5 times the
   robust noise of its spectrum, and two channels each side. The other
   channels' residual is noise, which the noise model gives, and stays out. A
   window without a line mask takes none. The window's log gives the flux
   and the channels added.
   The cube's model gives the sky only its departure from its own mean over
   the channels the continuum was fitted over (the window's line-free
   channels): each pixel's mean over those channels is then the continuum
   image's model, and no flux is counted twice. The fit leaves those channels
   of the cube without a mean, but its clean model can hold one: where the
   fit runs over emission (a line as broad as the window, which `cont.dat`
   calls continuum), the clean reaches the line's peak before the shallow
   negative the fit leaves beside it, and the mean of what it found is flux
   the continuum image's model holds already. Where the real cube keeps the
   continuum, both models come from the same visibilities and the mean is
   over all the channels. The window's log gives the mean taken out, in Jy
   per channel.
2. *The simulated MS*: `almasim simulation --visibilities-only
   --apparent-input` observes that cube with the member's row of `--metadata`
   and the `--noise-model` ([Simulation Workflow](simulation.md)). A clean
   model holds the real observation's calibration errors:
   `--noise-without calibration` leaves the noise model's own out.
3. *The image*: `image-from-ms --cube --pbcor --header-beam` on that MS, with
   the grid, clean limits, weighting and beams of the real window's delivered
   images (`--headers`). The phase centre is the simulated MS's, where the sky
   model is centred. The continuum is treated as the real window's was, read
   from its task log `REAL/SPW-<n>_<field>.log`: where the real fit subtracted
   it, `--uv-contsub --line-channels` with the line channels that fit left out
   (its "lines in channels"); where the real cube keeps the continuum (too few
   line-free channels), `--no-uv-contsub`, and the simulated cube keeps it too.
   The images take the spectral frame (`SPECSYS`) of the real window's cube,
   whose channels the sky model and so the simulated MS have, and the delivered
   image's `RESTFRQ`.

When the windows are done, each field's simulated windows are imaged together
where `REAL` has a `CONT_<field>` image of two or more windows: in
`OUTPUT/CONT_<field>/`, `image-from-ms --aggregate-continuum --aggregate-only`
on the simulated MSs of the windows the real image was made of (its task log's
"aggregate continuum of windows"). Each window's continuum is fitted without
the line channels its real fit left out: its own task's, which the simulated
cube was made with, or the real aggregate's for a window whose cube keeps the
continuum. The image takes the spectral frame (`SPECSYS`) of the real one.
The log is `OUTPUT/CONT_<field>.log`; a `CONT_<field>` folder that exists is
left as it is.

Each window's simulation takes its own seed: `--seed` (0) plus a number of
the window's folder name (`window_seed`). The windows of a member share a
metadata row, and a simulation's noise follows from its seed and its row, so
their own seeds make the windows' noise independent, as it is in the real
windows; a window simulated again has the same noise. Each window's cube
takes the channels of its own window of the archive's frequency support (see
[Simulation](simulation.md)), so windows of different resolutions each have
their own noise bandwidth. The simulated cube is imaged without a
size limit (`--max-cube-gb 100000`), in the command's own process
(`--backend sync`), with `--task-memory-gb` (48) for its WSClean. Besides the
sky model, the simulated MS and the images, a window's folder holds
`sim_ms_rows.csv` (the simulated MS's parameter rows) and
`sim_parameters.csv` (those rows with the real window's grid, clean limits
and beams).

`--parallel` windows run at a time (default 4), each step in a process of its
own on `--cores` cores (default 16): a job needs `--parallel` × `--cores` cores,
and the memory of `--parallel` simulations. A window's WSClean is stopped,
and the window fails, after `--task-timeout` seconds (default 86400): a cube of
about 2000 channels on 16 cores can need more. A window's log is
`OUTPUT/SPW-<n>_<field>.log`. A window whose folder exists in `OUTPUT` is left
as it is: remove the folder to redo it. To image a window again from the MS it
has, remove its image instead (the FITS products, `names.json`, `clean.log` and
`clean.done`): a folder holding the simulated MS and `sim_parameters.csv` and
no `clean.done` is imaged, not simulated. A simulation that runs past `--simulation-timeout`
seconds (default 21600, 6 hours) is started once more, and a second overrun
fails the window: a long-baseline window of about 1000 channels, four at a time
on 16 cores each, can need more. Each step runs in a process group of its own,
and every process in that group, workers included, is killed when the step ends
or is stopped. The command exits 1 when a window fails; the other windows
still run.

The products are then named after the delivered images
(`--keep-wsclean-names` leaves WSClean's names):

| Product | Name |
|---|---|
| Cube from continuum-subtracted visibilities | `<stem>.cube.I.contsub.fits` |
| Its primary-beam corrected cube, clean model, residual | `<stem>.cube.I.contsub.pbcor.fits`, `.contsub.model.fits`, `.contsub.residual.fits` |
| Its PSF, dirty cube, primary beam and line mask | `.contsub.psf.fits`, `.contsub.dirty.fits`, `.contsub.pb.fits`, `.contsub.linemask.fits` |
| A window's continuum image | `<stem>.mfs.I.fits` |
| The continuum of a field's windows together | `<member>.<field>_sci.spw<list>.cont.I.fits` |
| Its image, primary-beam corrected image, primary beam, model and residual at the middle of the band, and its spectral index | `...cont.I.tt0.fits`, `.tt0.pbcor.fits`, `.tt0.pb.fits`, `.tt0.model.fits`, `.tt0.residual.fits`, `...cont.I.alpha.fits` |
| A window's cube that keeps its continuum | `<stem>.cube.I.fits` |
| A simulated window's products | the same with `.sim` after `.I`: `<stem>.cube.I.sim.contsub.fits` |
| The continuum of the simulated windows together | `<member>.<field>_sci.spw<list>.cont.I.sim.fits` |

A continuum image's other products take the same endings
(`<stem>.mfs.I.model.fits`, `.residual.fits`, `.psf.fits`, `.dirty.fits`,
`.pb.fits`, `.pbcor.fits`). The self-calibration products and the `quality/`
folder keep their names.

`clean-quality`, `pb-correct` and `image-from-ms --skip-done` find a task by
WSClean's names (`wsclean-image.fits`, `wsclean-cube-image.fits`): run them
before the round trip names the products, or keep WSClean's names with
`--keep-wsclean-names`.

The `<list>` of a continuum of the windows together names the windows the image
was made of: a window left out of it (too few line-free channels) is not in
its name.

`<stem>` is the delivered image's name up to its kind, such as
`member.uid___A001_X3621_X1f5d.HD_163296_sci.spw25`. Where the member's
delivered image covers several windows together (`…_sci.spw17_19_21_23`), each
window's stem names its own window (`…_sci.spw17`). A product that already has
another name takes this one. `names.json` in each
folder maps the names to WSClean's, and the task folders of
`REAL/member.<uid>/` move up into `REAL`; a folder of the same name already in
`REAL` takes in their files. A simulated window's image, in
`clean/<ms>/SPW-0_FIELD-0/` while it is made, moves up into the window's
folder, its log and marker as `clean.log` and `clean.done`. A `.failed` marker
beside a `.done` one of the same task is an earlier attempt's, and is removed. `--dry-run` lists
the windows and the names and changes nothing.

### Provenance in the FITS headers

Every FITS a task writes says what it was made from, with the keywords of
ALMA's own pipeline images where ALMA has one:

| keyword | value |
|---|---|
| `PROPCODE` | the project code |
| `SGOAL`, `GROUP`, `MEMBER` | the science goal, group and member OUS UIDs |
| `SPW`, `FIELD` | the spectral window (its id in the MS) and the field imaged |
| `NEB`, `EBUID01` ... | the execution blocks imaged (all of a member's with `--by-member`) |
| `NMS`, `MSNAM01` ... | the MeasurementSets imaged |
| `ALMASVER` | the ALMASim version |
| `EFFFREQ` | in the continuum image of the windows together, the frequency (Hz) its flux refers to: the weighted mean frequency of its output channels, or, in the products at the middle of the band (`tt0`, `alpha`), `CRVAL3` |
| `CHFRQ001`, `CHWGT001` ... | in the averaged continuum products of the windows together, the frequency (Hz) and the imaging weight of each output channel the image is the average of: its primary beam is the mean of the beams at those frequencies by those weights |
| `PBNFREQ` | in the primary beam and the corrected image of the windows together, the number of frequencies the beam is the mean of |
| `ALPHASNR` | in `wsclean-alpha.fits`, the ratio of the image at the middle of the band to the noise of its residual below which the spectral index is blank |
| `HISTORY` | after WSClean's own record of its command line, each step of the task in the order it ran (`ALMASim: ...`): the window's extraction (a member's combination of its execution blocks), the continuum subtraction from the visibilities (with `--pipeline-line-free`, what `cont.dat` added to its line channels), and every WSClean command (self-calibration rounds included), with the task folder's paths written relative to it |

The OUS UIDs come from the delivery tree's `ous_index.csv`
([The delivery tree](downloads.md#the-delivery-tree)), looked up by the
execution block in the MS's name: `--ous-index` names it, and by default each
MS uses the `ous_index.csv` nearest above it, which finds the index of
everything `products download` fetched and calibrated. An MS that no index
lists keeps its execution block, MS, window and field. The images made from
another one (the continuum-subtracted cube, the primary-beam correction, the
self-calibration products and the `clean-quality` maps) copy these cards and
add a `HISTORY` line of their own.

The frequency axis carries two cards WSClean does not set from the data.
`SPECSYS` is `LSRK` for a task of `--by-member`, whose windows are regridded
onto an LSRK grid, and WSClean's `TOPOCENT` for one execution block's MS, whose
channels are topocentric. `RESTFRQ` is the delivered image's
(`image_rest_frequency_hz`, from `image fetch-headers`), so a viewer shows the
axis as velocities and matches the cube to the delivered one channel by
channel; a row without one leaves the card out.

### Cleaning quality

`almasim image clean-quality <output_root>` measures how much source signal
the clean left in the residuals of each task (in a delivery tree's root, the
tasks in the members' `images/` folders). It writes `quality.json` per
task (continuum and cube statistics), moment maps of the line and of the
residual for cubes (`quality/cube-*.fits`; `--no-moments` leaves them out),
and a summary CSV (`clean-quality.csv` in the root, or `--summary`).
`almasim.services.imaging.quality` documents each statistic.

- **Continuum**, around the brightest pixel of the restored image: `snr`
  (the peak over the residual noise), `residual_share_1beam` and `_2beam`
  (the residual within one or two beams of the source over the restored
  image there), `residual_peak_sigma`, `residual_core_sigma`,
  `residual_rings_sigma` (the residual's mean in rings out to 5 beams), its
  symmetric and antisymmetric parts, `model_flux_jy`, `model_components`
  and `noise_at_mask_creation_ratio` (WSClean's first noise estimate over
  its last: well above 1, the mask was built while sidelobes inflated the
  noise).
- **Cube**, with its channels split into line and line-free (the ranges the
  task log's "lines in channels" gives, else the source's spectrum):
  `channel_noise_mjy`, `linefree_residual_sigma` and `_share` (continuum
  left in the cube), `line_residual_share`, `line_residual_mean_sigma` and
  `line_residual_peak_sigma` (the residual over the line channels inside
  the line mask, `wsclean-cube-linemask.fits` or one built the same way),
  and `model_flux_jy`.
- **Maps**, in the task's `quality/` folder: `cube-mom0.fits` (Jy/beam
  km/s), `cube-mom1.fits` (km/s) and `cube-mom8.fits` (the peak, Jy/beam) of
  the line channels, and the residual's moment 0 over the line channels and
  over the line-free ones, `cube-residual-line.fits` and
  `cube-residual-linefree.fits`. A cube with no line channel has only the
  last.
- **The summary** has a row per task with the main statistics of both.

`continuum.diverged` and `cube.diverged` count how many times
WSClean stopped a clean for divergence (from the task's log, over every
pass): a continuum that diverged holds the diverged model in its restored
image and residual.

### Removing and compressing cubes

A window's cubes are each as large as its image cube: with `--pbcor` and the
`image` and `model` products a task holds four of them (`image`, `pbcor`,
`pb`, `model`). Two options act on each cube by name, as the task's last
step, after the line mask, the continuum subtraction and the primary-beam
correction have read what they need:

| Name | File |
| --- | --- |
| `image` | `wsclean-cube-image.fits` |
| `pbcor` | `wsclean-cube-image.pbcor.fits` (`--pbcor`) |
| `model` | `wsclean-cube-model.fits` |
| `residual` | `wsclean-cube-residual.fits` |
| `contsub` | `wsclean-cube-image.contsub.fits` (`--contsub`) |
| `psf` | `wsclean-cube-psf.fits` |
| `pb` | `wsclean-cube-pb.fits` (`--pbcor`) |
| `dirty` | `wsclean-cube-dirty.fits` |

- `--cube-remove image,pb` deletes those cubes. Any cube may go, the image
  cube included, as long as one cube remains.
- `--cube-compress model` writes `wsclean-cube-model.fits.gz` in place of the
  FITS file (gzip, lossless). A clean model is mostly zeros and shrinks some
  two hundred times; an image cube shrinks by less than half. astropy and
  CARTA open the compressed file as they open the FITS file.

```bash
# keep only the clean model, compressed, and the primary-beam corrected cube
almasim image image-from-ms /data/deliveries /data/deliveries --by-member --cube \
    --cube-products image,model --pbcor \
    --cube-remove image,pb --cube-compress model
```

A name must be of a cube the run makes, and no cube is both removed and
compressed. The task's log names each cube removed or compressed, with its
size before and after, and its marker lists the files it is left with. A
rerun with the same options finds the task done by the first cube of the
table it keeps.

`image compress` and `image restore` do the same to the cubes of tasks that
have finished, and undo it:

```bash
# what would be compressed, and how large it is
almasim image compress /data/deliveries --dry-run
# the models and the primary beams of every task under the folder, four at a time
almasim image compress /data/deliveries --cubes model,pb --jobs 4
# back to the FITS files, byte for byte
almasim image restore /data/deliveries --cubes model
```

The folder is one cube, a task's folder, an `image-from-ms` output directory
or a delivery tree, where the members' `images/` folders are searched.
`--cubes` takes the names of the table (all of them by default) and
`--include` globs of other file names, such as `'*.cube.I*.fits'` for
products under their delivered names. A cube is replaced only once its other
form is written whole, so an interrupted command leaves every cube readable.

Every command that reads a task's cubes reads the compressed ones as it reads
the FITS files: the simulation's `--input`, `clean-quality`, `pb-correct`,
the noise fit and its image statistics, and the round trip, whose products
keep the `.gz` under their delivered names. A FITS file is read a channel at
a time from the disk; a compressed cube is decompressed whole into memory, so
a command that reads a 20 GB cube needs that much memory for each compressed
cube it opens, and a few minutes to decompress it.

## Web console

The [web console](console.md) uses the same commands:

- *Imaging* runs `compute-parameters`, `image-from-ms` and `clean-quality`
  on a folder of calibrated MeasurementSets and follows the windows as they
  finish.
- *Products* shows the images and cubes side by side with their cleaning
  quality, and runs the Wiener preview of a simulation's dirty and beam cubes.
