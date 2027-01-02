# Changelog

What changed in ALMASim, by month and by subject, with the pull requests that
did it. The documentation in `docs/` describes what ALMASim does today; this
file is where its history is kept. Dependency bumps are left out.

To see everything merged in a period:

```bash
gh pr list --state merged --search "merged:2026-10-01..2026-12-31" --limit 600
```

## January 2027

**The round trip on many members**

- Each window of a round trip is simulated with its own seed. With one seed
  for a member, its windows held the same noise, channel for channel, and
  their image together had the noise of one window.
- An input cube (`--input`, the round trip) takes the averaging and the noise
  bandwidth of the window of the archive's frequency support that holds it,
  not of the window the row's frequency falls in: in a member whose windows
  differ in resolution, the noise of the others was 1.3 to 1.9 times too
  high.
- A cube has its window's channels when their width is the window's within
  1%, not 0.1%: the pipeline's cubes of narrow windows are gridded on
  channels up to 0.2% wider, and their simulation took the channel width for
  the noise bandwidth, 1.3 times too much noise.
- The windows of a member are simulated on the same tracks with the same
  antennas: `almasim simulation --observation-seed` seeds each execution
  block's track and antennas apart from the noise, and `image round-trip`
  gives every window of a member the run's seed for them. With its own seed
  for everything, each window was observed at its own hour angle (elevations
  from 47 to 75 degrees within one member) with its own draw of the antennas.

**A member whose execution blocks number their windows differently**

- `image fetch-headers` matches a window to the pipeline's images through
  the member's numbering of its windows, found by window name. It matched on
  each execution block's own number, so in a member whose blocks number the
  same windows apart, the blocks that differ from the images' numbering had
  no header for some windows and the header of another window for others,
  and `--by-member` imaged those windows from the other blocks alone (three
  of four windows from four of seven blocks in one member of the pilot
  batch) (#668).

## December 2026

**Comparing ALMASim's images with ALMA's own, and the round trip**

- `image alma-selfcal` replays the self-calibration ALMA's pipeline applied to
  a member, and `image image-from-ms` takes defaults suited to a comparison
  with ALMA's products (#631).
- `image round-trip`: each imaged window of a member is simulated from its own
  clean models with a noise model and imaged as the real one was (#633). Each
  field's simulated windows are also imaged together, as the real continuum
  of the windows together is (#641).
- Images carry the delivered image's rest frequency (`RESTFRQ`), and simulated
  images the spectral frame of the real cube (#634).
- A window with too few line-free channels for the continuum fit is fitted
  over the ALMA pipeline's `cont.dat` ranges alone; a round trip's sky model
  counts the continuum once; the continuum of the windows together is named
  after the windows it was made of (#636).
- A simulation of a real image's clean model (`--input`, the round trip) has
  the window's noise bandwidth: its noise was 1.63 times too high, the
  image's LSRK channels being taken for channels of another width.
- A cube's line mask keeps only the islands that hold a line, so the second
  clean pass leaves the noise peaks of a wide window alone (#642).
- A round trip's sky model holds what the cube's clean left of the line, so
  the simulated cube shows the line flux the real one does
  (`--sky-residual`).
- With `--pipeline-line-free` the line-free channels are the ALMA pipeline's
  `cont.dat` continuum ranges alone, the archive's own continuum bandwidth
  (ALMASim's search had also removed a quarter of them in X3734_X6a, a noise
  1.17 times the archive's). The continuum of the windows together is cleaned
  to the threshold of the delivered image of the windows together; it had
  taken the first window's, twice as high there, which left a ring of the
  disk in the residual.
- The continuum image of the windows together carries the frequency its flux
  refers to (`EFFFREQ`, the weighted mean of its output channels'): with
  windows of unequal continuum bandwidth it is not the middle of the band,
  and two members of 2023.1.00360.L read 10 to 17% above ALMA's `tt0` images
  for that reason alone (#649).
- `--cube-remove` and `--cube-compress` delete or gzip each cube of a task by
  name once the task has finished with it, the image cube included: the four
  cubes of each window (image, pbcor, pb, model) put the clean models of
  every cycle 11 member near 160 TB, 40 TB a cube, and a compressed model is
  some two hundred times smaller. The simulation's `--input`, `clean-quality`,
  `pb-correct`, the noise fit and the round trip read the compressed cubes;
  `image compress` and `image restore` compress the cubes of finished tasks
  and give them back (#659).
- In the continuum image of the windows together each window weighs by its
  line-free bandwidth: the line channels of its fit are flagged before the
  joint image, where the fitted continuum had filled them and given every
  window its whole bandwidth. On SPT0402-45 (2023.1.00854.S) the noise goes
  from 1.08 to 0.99 times that of ALMA's image and the flux from 6% to 4%
  above it, within 1% of ALMA's own windows at the image's frequency. The
  task also writes the image, the clean model and the spectral index at the
  middle of the band (`wsclean-image.tt0.fits`, `wsclean-model.tt0.fits`,
  `wsclean-alpha.fits`), the counterparts of ALMA's `tt0` and `alpha`
  products. On two fields of 2023.1.00360.L, where ALMA's image is a `tt0`
  at 101 GHz and the averaged image sits at 106 GHz, the image at the middle
  of the band is 3 to 5% above ALMA's, against 12 to 17% for the averaged
  image (#660).
- The image at the middle of the band is the ALMA pipeline's two-term image:
  the residual is fitted over the output channels as the clean model is
  (`wsclean-residual.tt0.fits`), so emission that was not cleaned is at the
  middle of the band too, the spectral index is that of model and residual
  together, and the noise is the fit's there. The log says how many times
  the averaged image's noise that is, and which of the two images the ALMA
  pipeline makes of the band (two terms above a fractional bandwidth of
  0.1) (#665).
- The continuum image of the windows together is primary-beam corrected with
  the mean of the beams of its output channels by their imaging weights,
  where it had taken the beam at the middle of the band: its header lists
  the channels (`CHFRQ001`, `CHWGT001` onwards). On two fields of
  2023.1.00360.L, whose image sits at 106 GHz in a band centred on 101 GHz,
  the beam at the middle was 5% too high at 24 arcsec from the centre and
  15% at 38. With the mean beam the noise of G18.61-0.07, whose rings hold
  little emission, is that of ALMA's windows, each corrected with its own
  beam, ring by ring (1.00 where it was 0.87 to 0.92 from 28 arcsec
  outwards). The image at the middle of the band keeps the beam there, in
  `wsclean-pb.tt0.fits` (#666).

**Documentation and the archive stages**

- The documentation is reviewed against the code, with an overview page, this
  changelog, and the pages served by `almasim mcp` (`list_docs`, `read_doc`);
  `image alma-selfcal`, `image round-trip` and `noise report` run as jobs
  (#643).
- Unpacking several execution blocks in a delivery tree reports its
  MeasurementSets, so their calibration follows; `ous_index.csv` lists a raw
  MS unpacked outside the tree; `visibilities extract` leaves a member's
  calibration archives alone; `almasim predict` takes `*.ms.split.cal` (#644).

## November 2026

**Noise models released: `alma@2` to `alma@8`**

- `alma@2`, validated on 70 real windows (#551); `alma@3`, per-band
  efficiency (#552, #558); `alma@4`, the TDM correlator efficiency and the
  in-scan phase fitted in time (#559, #560, #562); `alma@5`, refit on 127
  windows with bands 8 to 10 (#582); `alma@6`, the 7 m array's efficiency
  refit on 148 windows (#588); `alma@7`, with the wind, the instrument's own
  non-closing error and each antenna's own noise level (#595, #609, #611);
  `alma@8`, with gain and baseline errors taken from bright-continuum windows
  (#619, #623).
- New noise components and physics: per-dish in-scan phase (#579), arrays of
  two dish sizes (#580), a frozen-flow phase screen (#589), instrumental
  baseline errors (#590), band 1's residual bandpass ripple (#591), a
  receiver temperature that changes with frequency (#612, #613), noise
  component groups (#630).
- Validation made faithful to each real window: its array (#536), its
  channels, antennas, baselines and integration time (#554, #566, #583), the
  whole time on source (#555), the jackknife of the continuum (#599), a
  band's median against its own uncertainty (#614), no simulated line and no
  diverged cubes (#615, #567).
- `noise extract` measures the total-power dishes an array correlates (#584),
  weighs flags by integration time (#587) and writes a report explaining
  every quantity (#594, #597).

**Imaging**

- Each execution block observes on a track of its own (#538).
- MSs and images are written into the delivery tree's member folders (#593);
  `products download` brings each primary-beam-corrected image's primary beam
  and writes the image before correction (#592).
- `--pipeline-line-free` leaves ALMA's `cont.dat` line channels out of the
  continuum fit (#610).
- Imaging parameters from the delivered images' FITS headers (#598); cubes on
  the delivered grid and beam, and the simulation of a clean model (#630).
- The continuum of all the windows of a field imaged together (#620), cleaned
  to the mfs image's limits (#622); member-level images labelled LSRK (#621).
- A simulated window self-calibrated as its real one was (#617).
- A Slurm run whose tasks all finished ends as completed: a cancelled worker
  job is marked closed, where the cluster's shutdown raised an
  `AssertionError` on a job still marked `running` and the run's own Slurm
  job ended as failed (#661).

**Tools**

- `almasim mcp`: the commands as an AI assistant's tools (#616); the project
  handbook `.claude/CLAUDE.md` (#618).
- The shared install keeps its Python under its own prefix (#608).

## October 2026

**MADIV-16: deeper cleaning and what it leaves (17 to 19 October)**

- Auto-masking by default, wider compact-array images, a continuum restart
  and the cube line mask (#259); cubes keep dirty, image, model, psf and
  residual (#246).
- Self-calibration with CASA before imaging, `--selfcal` (#260), and what it
  removed kept as products, `--noise-products` (#265).
- Continuum subtraction in the visibilities, `--uv-contsub` (#261).
- `image clean-quality`: residual statistics and moment maps (#263).
- Primary-beam correction (#266).

**MADIV-28: one implementation of everything (19 to 21 October)**

- A regression gate: golden runs of the whole chain in CI, on a fixture and
  through Slurm in a container, with versioned baselines (#272 to #275).
- The code base de-duplicated and split into packages: one WSClean command
  builder (#350), one primary beam (#317, #356), one channel grid (#369), one
  seed for every random draw (#381), one sky-model registry and contract
  (#333, #336), one way to open MS tables (#367), services for the archive
  stages and the imaging planner (#379, #380), a `cli/` package with a
  generated reference (#377, #387), and the test tree following `src` (#394).
- Fixes found on the way: visibility prediction (#280, #388), the
  python-casacore MS backend (#284), hour-angle tracks (#347), simulated MSs
  with the target intent, dish sizes and XX/YY (#382).

**The web console and runs on a cluster (21 October)**

- Run folders with manifests, a job wrapper, site and user profiles,
  `almasim doctor`, a Slurm executor, a command policy, `almasim submit` and
  `almasim jobs`, and pipelines of runs that wait for runs (#413 to #420).
- `almasim serve`: the console's API (commands, jobs with live events, files,
  cluster) and its pages (jobs, run, archive, imaging, simulation, products
  viewer, home, settings), shared runs and the team view (#421 to #440).
- A shared install with `almasim update-shared` (#443, #461), and the Open
  OnDemand app (#456 to #458).

**A noise model measured on real data (22 to 30 October)**

- Simulated visibilities carry ALMA's calibration residuals and correlated
  noise (#462); noise follows Tsys across a window (#472); per-antenna ripple
  and per-baseline errors (#473, #474); radiometer noise per visibility
  (#475); channels at the archive's resolution (#476); a member observed in
  execution blocks, each with its share of the antennas (#477 to #479); the
  two hands' independent noise (#480); receiver temperatures and efficiency
  calibrated on ALMA's Tsys (#481).
- The noise model as versioned data made of selectable components (#482 to
  #484), and its pipeline: `noise extract` (#485), `aggregate` (#487),
  `validate` and `compare` (#488), `fit` (#490), `promote` (#489), `windows`
  (#508).
- Noise models in the console: the team's own models in a site folder (#509),
  chosen on the Simulate page (#510), built, checked and released from the
  Noise models page (#511, #512).
- Tsys from the ALMA Technical Handbook's equations (#528); each window's own
  PWV (#529).

**Simulation and the archive (28 to 31 October)**

- External sky-model cubes simulated on their own grid (#497);
  `--background-mode` (#496); `--ms-export` writes the simulated
  MeasurementSet (#514); `--row-idx` simulates exactly that metadata row
  (#460); martini 3 for TNG sources (#470).
- Calibration skips execution blocks ALMA delivered without calibration
  (#499); single files downloaded from inside the product tars (#530);
  calibrated MSs in the ALMA delivery tree with its index (#531).
- Provenance in every imaging FITS header (#533); a member imaged from all
  its execution blocks, `--by-member` (#535).

## Earlier

- July and August 2026: lint and download fixes, security bumps (#194, #218).
- March to May 2026: the refactor into services shared by the CLI and the
  API (#112, #113, #114, #177, #180), batch cleaning from the command line
  (#160), degridding (#176), the Dask Slurm backend (#178), calibration runs
  from the CLI (#179).
- 2024: the first simulator, its local and parallel runs and its interface.
