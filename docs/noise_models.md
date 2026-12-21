# Noise Models: a Complete Guide

This page explains, from the beginning, how ALMASim makes its simulated
visibilities look like real, calibrated ALMA data, and how you can measure,
build, test and release the description it uses. It assumes no knowledge of
radio interferometry beyond what it explains, and no knowledge of ALMASim's
internals.

It has four parts:

1. [What a noise model is](#what-a-noise-model-is): the ideas, in plain words.
2. [Using a noise model in a simulation](#using-a-noise-model-in-a-simulation):
   the commands you need to simulate with one, and to pick its parts.
3. [The components, one by one](#the-components-one-by-one): for each part
   of the model, what it is physically, how it shows in real data, exactly
   how it is measured and fitted, how the measurements become the model's
   value, and exactly how the simulator applies it.
4. [A complete worked example](#a-complete-worked-example-from-real-data-to-a-released-model):
   from real archive data to a new, validated, released model, with every
   command and every file, and the numbers real windows give.

[Noise](noise.md) is the shorter overview: the noise a run has without a
model, how ALMA's channels follow from the archive's resolution, and a
summary of the commands. Every option is in the
[command-line reference](cli.md#almasim-noise).


## What a noise model is

### Visibilities, in one paragraph

An interferometer like ALMA does not take pictures. Every pair of antennas
(a *baseline*) measures, many times a second and in many frequency
*channels* at once, one complex number called a *visibility*: the amount of
sky structure at the scale and orientation set by the antennas' separation.
An image is made afterwards by Fourier-transforming many visibilities. ALMA
keeps its visibilities in a *MeasurementSet* (MS), a table with one row per
baseline and time (an *integration*, a few seconds long), each row holding
one visibility per channel and per *hand* of polarisation (XX and YY).

### What a real visibility holds besides the sky

A real, calibrated visibility is the sky's visibility plus things that are
not sky. ALMASim calls each such thing a **component** of the noise model:

| Component | In one sentence |
| --- | --- |
| `radiometer` | Random thermal noise, whose size follows from the system temperature, the dish size, the channel's bandwidth and the integration time. |
| `atmospheric_tsys` | That noise is larger at frequencies where the atmosphere absorbs (oxygen, water lines). |
| `receiver_ripple` | The receiver adds a smooth, slow ripple of the noise across the window. |
| `channel_correlation` | The noise of neighbouring channels is not independent: the correlator smooths it. |
| `antenna_ripple` | Each antenna's noise has its own smooth ripple across the window. |
| `antenna_sefd` | Each antenna's noise has its own level: the antennas' Tsys and efficiency differ. |
| `antenna_gains` | Calibration leaves each antenna's amplitude and phase slightly wrong, scan by scan. |
| `slow_phase` | The atmosphere's water vapour delays the signal differently above each antenna; calibration removes most of it, not all. What is left changes from scan to scan. |
| `fast_phase` | The same delay also changes faster than calibration can follow, within a scan. |
| `baseline_errors` | A small error per baseline that does not belong to either antenna, so calibration cannot remove it. |

A **noise model** says which of these components a simulation applies and
how strong each one is. It is a small JSON file. ALMASim ships the released
ones (`alma`, versions 1 to 8, set from measurements of 100 to 248 real,
calibrated ALMA cycle 11 windows; `alma` alone names version 8, `alma@8`,
which passed every check of `noise validate` on 100 windows; each file's
`provenance` says where its values come from, and
[the table of versions](#the-released-versions) what each was validated on)
and you can write or build your own.

### Words used on this page

- **Window** (spectral window, spw): one contiguous band of channels in one
  observation. The measurements are made per window.
- **Scan**: a stretch of a few minutes on the target between calibrator
  visits; calibration solutions hold for a scan.
- **WEIGHT**: the MS column that says how noisy each visibility is, as
  1 / sigma^2. A visibility whose noise matches its WEIGHT has
  (noise variance) x WEIGHT = 1.
- **Tsys**: the system temperature, in kelvin. It measures how much noise
  the whole system (receiver plus atmosphere) adds. ALMA measures it during
  every observation and stores it in the MS's `SYSCAL` table.
- **Released model**: a model file shipped in ALMASim, named and versioned
  (`alma@1`). It is never edited; a change becomes a new version.
- **Candidate model**: any other model file, for example one you built from
  your own measurements. You can simulate with it straight away; it becomes
  a released version only after it passes validation.


## Using a noise model in a simulation

### The shortest path

```
almasim simulation --metadata-path rows.csv --row-idx 0 \
    --output-dir sims/ --project-name demo --noise-model alma
```

`--noise-model` names a model:

| You write | You get |
| --- | --- |
| `alma` | the newest released version of `alma` |
| `alma@1` | exactly version 1 of `alma`, even after newer ones are released |
| `path/to/model.json` | the model in that file (a candidate, or any model) |
| `'{"name": "x", "version": 1, "components": {...}}'` | a model written inline |
| `none` (or leaving the option out) | no noise model: white noise set by the run's target S/N |

`--corruptions` is an alias of the option. It also takes flat JSON objects
of `CorruptionModel` fields (`{"gain_amp_rms": 0.05}`), turned into
components.

### Choosing components

Every component can be switched off, or you can keep only some:

```
# Everything alma has, except the in-scan phase and the baseline errors:
almasim simulation ... --noise-model alma --noise-without fast_phase,baseline_errors

# Only the thermal noise and its channel correlation:
almasim simulation ... --noise-model alma --noise-only radiometer,channel_correlation

# The thermal noise alone, without what calibration leaves on the signal
# (a clean model of real data already holds the real observation's own):
almasim simulation ... --noise-model alma --noise-without calibration
```

`thermal` and `calibration` are groups: each names several components
([Noise Models](noise.md#noise-models) lists them).

The components are **separable**: each one that draws random numbers draws
them from its own stream, so switching one off leaves the other components'
realisations as they were. Two runs with the same seed, one with and one
without `fast_phase`, differ only by the fast phase. (`channel_correlation`
is the exception: it shapes the thermal noise itself, so switching it off
changes the thermal noise's draws.)

A selection is part of the model's identity. The run records it: in the
products' metadata (`noise_model`: name, version, label such as
`alma@1 without fast_phase,baseline_errors`, the SHA-256 of the model's JSON,
and the components applied), in `sim_params_<idx>.txt` (`Noise Model: ...`)
and in the exported MS's `HISTORY` table.

### Looking at models

```
almasim noise show                    # the released models and their versions, and where each comes from
almasim noise show alma               # one model: each component, on or off, with its values
almasim noise show alma --json        # the model's JSON
almasim noise show my-candidate.json --noise-without slow_phase
almasim noise show alma --noise-only thermal   # as a run with that choice applies it
almasim noise components              # every component and every parameter, with its meaning
almasim noise schema -o schema.json   # the JSON Schema a model file must satisfy
```

### The team's own models

Besides the models released with ALMASim (`alma`), a site can keep its own:
the same `<name>-<version>.json` files in one folder, which every user's
simulations and the console's Simulate page see. The folder is the site
profile's

```toml
[tools]
noise_models = "/SKAO_data/cycle11/almasim/noise-models"
```

(the shared install makes it, group-writable), or the folder
`ALMASIM_NOISE_MODELS` names, which wins. Jobs get the profile in their
environment, so a Slurm job resolves `--noise-model zwicky-alma@1` as the
console does. A model there is named like a released one (`zwicky-alma`, the
newest version; `zwicky-alma@1`), but may not take a released model's name:
`alma` is always ALMASim's own, and a file `alma-2.json` in the folder is
ignored with a warning, as is a file that does not load or whose name
disagrees with the model it holds. `almasim noise show` marks each model
`(package)` or `(site)`. A model is released into the folder with `almasim
noise promote … --site --name zwicky-alma` (the console's *Release…* on the
Noise models page), only with a passing validation; its provenance notes
who released it and when.

### From Python

```python
from almasim.services.noise_model import released_model, resolve_noise_model
from almasim.services.simulation import SimulationParams

alma = released_model("alma", 1)
quiet = alma.select(without=["fast_phase", "baseline_errors"])
print(quiet.label(), quiet.sha256()[:12])  # alma@1 without fast_phase,baseline_errors
params = SimulationParams.from_metadata_row(row, ..., noise_model=quiet)

candidate = resolve_noise_model("noise/candidate.json")
```

### The model file

This is `alma@1`, annotated (the real file has no comments):

```
{
  "schema_version": 1,          // the file format's version
  "name": "alma",               // lower case, digits, - and _
  "version": 1,                 // a released version never changes
  "description": "...",
  "provenance": {               // where the values come from
    "method": "hand-set from per-window fits",
    "data": "MADIV-16, 100 windows of ALMA cycle 11 calibrated data",
    "windows": 100,
    "date": "2026-10-25",
    "notes": "...",             // which value comes from which windows
    "values": null              // filled by noise aggregate: per value, n windows and spread
  },
  "settings": {                 // values several components share
    "scan_length_s": 300.0,     // gains, slow phase and baseline errors hold for one scan
    "outer_scale_km": 3.0       // the largest scale of the turbulent screens
  },
  "components": {               // a component left out is not applied
    "radiometer": {"receiver_temperature_k": [...], "aperture": [...],
                   "quantisation_efficiency": 0.96, "correlator_efficiency": 0.88},
    "atmospheric_tsys": {},
    "receiver_ripple": {"rms": 0.02},
    "channel_correlation": {"rho1": 0.6667, "rho2": 0.1667},
    "antenna_ripple": {"rms": 0.02, "scale_mhz": 120.0},
    "antenna_gains": {"amp_rms": 0.08},
    "slow_phase": {"path_um_1km": 80.0, "slope": 0.45},
    "fast_phase": {"path_um_1km": 40.0, "slope": 0.3, "coherence_s": 10.0},
    "baseline_errors": {"amp_rms": 0.06, "phase_rms_deg": 2.5}
  }
}
```

`alma@2` has the same components and settings, with the values the
parameter tables below list; its radiometer sets `forward_efficiency`, and
its `provenance.values` give each value's window count and spread.
`alma@3` has `alma@2`'s values but for its radiometer, which adds an
`efficiency_scale` per dish and band and the apertures fitted with it.
`alma@4` has `alma@3`'s values but for a `tdm_efficiency` on its
radiometer, with the band scales fitted beside it, an in-scan phase
(`fast_phase`) fitted from the visibilities' change with time, and the
baseline errors left after it.
`alma@5` adds an in-scan phase per dish (`fast_phase.dishes`) and a
spread between observations (`log_spread`), and its values come from 127
windows: the 100 MADIV-16 windows and 27 of bands 8 to 10, 15 of them in
band 9, which set its band 8 to 10 receiver temperatures and efficiency
scales.
`alma@6` has `alma@5`'s components, and its values come from 148 windows:
`alma@5`'s 127 and 21 more 7 m windows in bands 6 to 10, each 7 m window's
efficiency measured on its own 7 m dishes' baselines. They set its 7 m
aperture (a 15 um surface) and the 7 m band scales of bands 9 and 10
(1.026 and 0.644, from 16 and 5 windows).
`alma@7` adds each antenna's own noise level (`antenna_sefd`), frozen flow
for the in-scan phase (`fast_phase.wind_mps`, 8.5 m/s) and the instrument's
own non-closing error (`baseline_errors`' `instrumental_amp_rms` and
`instrumental_phase_rms_deg`: 0.955 and 0.745 of the windows' non-closing
error in amplitude and phase, the continuum term keeping the rest in
quadrature), and its values come from 248 windows: `alma@6`'s 148 and 100
more in bands 1 to 9, 41 of them 7 m, which set a 7 m efficiency scale in
every band from 2 to 10.
`alma@8` has `alma@7`'s values but for the antenna gains' amplitude
(`antenna_gains.amp_rms`, 0.050) and the baseline errors (`baseline_errors`'
four values), which come from the 14 of those 248 windows whose continuum
S/N is at least 250 (`noise aggregate --bright-snr 250`).

#### The released versions

Each file's `provenance` records the windows its values were set from
(`windows`) and, in its `notes`, the validation it passed:

| Version | Values set from | Validated on | Verdict of `noise validate` |
|---|---|---|---|
| `alma@1` | 100 windows | not recorded | none recorded |
| `alma@2` | 100 windows | 70 windows | passed every check |
| `alma@3` | 100 windows | 70 windows | passed every check |
| `alma@4` | 100 windows | 70 windows | passed every check |
| `alma@5` | 127 windows | 100 windows | passed every check |
| `alma@6` | 148 windows | 100 windows | passed every check |
| `alma@7` | 248 windows | 100 windows | passed every check |
| `alma@8` | 248 windows | 100 windows | passed every check |

Every released file carries the same `description`, a generic label of what
a model holds; a version's own data, method and validation are in its
`provenance`, which is the reference.

Every component also takes `"enabled": false`, which keeps it in the file but
does not apply it. Parameters have bounds (a correlation between 0 and 1, an
rms not below 0, ...); a file with an unknown component, an unknown
parameter or a value out of bounds is refused with a message naming it.
`almasim noise schema` prints the full JSON Schema, also kept in the
repository as [`docs/noise-model.schema.json`](noise-model.schema.json).


## The components, one by one

Each section answers the same five questions:

1. **What it is**, physically.
2. **How it shows in real data.**
3. **How it is measured** from a real window: by `almasim noise extract`
   (which needs only the calibrated MS) or `almasim noise fit` (which also
   needs the window's clean model, from imaging it).
4. **How it becomes the model's value**: by `almasim noise aggregate`, over
   many windows.
5. **How the simulator applies it.**

Two measurement ideas recur, so they are explained once here.

**Channel differences.** The sky changes little from one channel to the
next, the noise changes completely. So the difference of a visibility in
channel k and in channel k + l is almost pure noise, and its spread measures
the noise without knowing the sky. For complex noise with variance sigma^2
in each of its real and imaginary parts, independent between channels,

```
mean |V(k) - V(k+l)|^2 = 2 x 2 sigma^2 = 4 sigma^2
```

so `|V(k) - V(k+l)|^2 / 4` is an estimate of sigma^2, and multiplied by the
visibility's WEIGHT it should be 1 if WEIGHT is right. If neighbouring
channels are correlated by rho_l, the difference is smaller,
`4 sigma^2 (1 - rho_l)`, which is how the correlation is measured (below).
`noise extract` averages these quantities over many rows (evenly spread over
the observation, up to `--max-visibilities`, 40 million by default), leaving
out any value 20 times above its channel's median (a spectral line's edge,
interference: noise alone exceeds that about once in a million).

**Data over model.** On a bright source, divide each visibility by what the
clean model predicts for it: what is left, `V / M`, is 1 for perfect data,
and its phase and amplitude show what calibration left behind. `noise fit`
does this per *group*: all the integrations of one baseline in one scan,
`r = sum(w V conj(M)) / sum(w |M|^2)`, with w = WEIGHT / scale. It keeps the
groups where the model is bright enough to see small errors (the group's
signal-to-noise above 10, i.e. `sum(w |M|^2) > 100`), sorts them by baseline
length into 10 bins (log-spaced between the 0.5th and 99.5th percentile of
the baseline lengths) and, per bin, takes the rms of the phase of r and the
mean of ln|r|. Thermal noise alone also scatters r; how much is computed for
the same groups (a reference, below), and only the excess over it is
attributed to the component being fitted.

### `radiometer`: the thermal noise

**What it is.** Every receiver adds random noise. Its size follows the
*radiometer equation*: the noise of one visibility (per real and imaginary
part, in Jy) is

```
sigma = SEFD / (eta_c sqrt(2 n_pol dnu t))      with      SEFD = 2 k Tsys / (A eta_a)
```

where `k` is Boltzmann's constant, `Tsys` the system temperature, `A` the
dish's area, `eta_a` its aperture efficiency, `eta_c` the quantisation and
correlator efficiency, `n_pol = 2` the hands averaged into Stokes I, `dnu`
the channel's *noise bandwidth* (wider than its width when channels are
smoothed; the MS's `EFFECTIVE_BW`) and `t` the integration time. `Tsys` is
the receiver's temperature `Trx` plus the sky's (with `atmospheric_tsys`,
referred to above the atmosphere). With natural weighting, N antennas over a
total time `t_total` give ALMA's image sensitivity
SEFD / (eta_c sqrt(n_pol N(N-1) dnu t_total)). A Monte Carlo test
(`tests/unit/test_noise_regression.py`) draws a simulated channel's
visibilities and checks that both hold, and that each row's WEIGHT is one
over its noise variance.

**How it shows in real data.** As noise that is the same, on average, in
every channel and on every baseline, and that integrates down as 1/sqrt(t)
in images.

**How it is measured** (`noise extract`):

- *The noise against WEIGHT.* From the lag-3 channel differences (three
  channels apart, independent even for smoothed channels), per channel,

  ```
  var3(k) = mean over rows and hands of |V(k) - V(k+3)|^2 / 4 x WEIGHT
  scale   = mean over channels of var3
  ```

  `scale` is 1 when the MS's WEIGHT matches its noise. Real ALMA data give
  1.0 to 1.3 (the pipeline's weights are slightly optimistic); it is
  recorded as `thermal.scale`.
- *One visibility's noise.* Stokes I, `I = (XX + YY) / 2`, from its lag-3
  differences: `sigma_I^2 = mean |I(k) - I(k+3)|^2 / 4` (values 20 times
  their channel's median left out), and the *unit noise*
  `unit = sigma_I sqrt(t w)` (`visibility.unit_jy`, in Jy s^0.5 Hz^0.5),
  which no longer depends on the integration time `t` and channel width
  `w` (the MS's `CHAN_WIDTH`), so windows can be compared.
- *Tsys.* From the MS's `SYSCAL` table: the Tsys window on the same baseband
  that covers the science window's channels, its spectrum's median over
  antennas and times, the mean of its two hands, its rolled-off edges
  (1/32 of its channels at each end) left out, interpolated onto the
  science channels (`tsys.median_k`, and its shape, below).
- *The efficiency it implies.* Solving the radiometer equation for the total
  efficiency with the measured Tsys and unit noise:

  ```
  eta = 2 k Tsys_rms / (2 A unit) / sqrt(EFFECTIVE_BW / w)
  ```

  (`visibility.efficiency`, with the Tsys in kelvin and the unit noise
  converted to SI; it is eta_a x eta_c, 0.4 to 0.65 on real data).
  `Tsys_rms` is the rms of the Tsys spectrum over the window, not its median:
  the unit noise is the rms over the channels, and each channel's noise
  follows its own Tsys. In the wing of an atmospheric line, where Tsys
  climbs 10-20% across a band 8 window, the median would put that rise into
  the efficiency, and the simulator, whose noise follows the same Tsys
  spectrum, would then count it twice.

**How it becomes the model's value** (`noise aggregate`):

- *Receiver temperatures.* For each 12 m window with a Tsys, a PWV (the
  window's precipitable water vapour, its `pwv`, given to
  `noise extract --pwv`) and
  an elevation, ALMASim's own Tsys model (the base model's equation; see
  `forward_efficiency`) is evaluated at `Trx` = 0 K and 100 K (it is linear
  in `Trx`) to find the `Trx` that gives the measured median Tsys. The median over the windows of each row of the table (one
  band, or bands 2-3 and 9-10 together) replaces that row's receiver
  temperature.
  A row with at least eight such windows also gets a slope across its
  frequencies when the windows' noise shows one. The simulated noise follows
  the system temperature over the efficiency, and a band has one efficiency
  about its dish's curve, so the slope is fitted to the temperatures the
  noise needs: each window's Tsys is divided by its measured efficiency
  relative to the median of the windows of its dish, band and kind of
  channels (TDM or FDM; groups of at least three windows), and the `Trx`
  that gives this Tsys is found as above. The slope is the Theil-Sen slope
  of these `Trx` against the windows' frequency (`slope_k_per_ghz`), kept
  when its 95% interval leaves zero out, about the median frequency of the
  row's windows (`center_ghz`). The row's `trx_k` is then the median of the
  `Trx` the windows' Tsys gives, brought to that frequency along the slope,
  and `provenance.values` records the slope with its 16% and 84% bounds. A
  row whose windows' noise needs one temperature has no slope.
- *Aperture efficiency.* For each dish size (12 m, 7 m), Ruze's law
  `eta_a(nu) = eta0 exp(-(4 pi eps nu / c)^2)`, the surface's rms `eps`
  costing more at higher frequency, is fitted (robustly, in log) to the
  windows' `efficiency / eta_c`. A dish size needs at least five windows
  (or `--min-windows`, if more).
- *TDM windows.* ALMA's correlator makes a window's channels in one of two
  modes: TDM, whose native channels are 7.8125 MHz or wider (a 2 GHz window
  in 128 channels, for continuum), and FDM, whose native channels are under
  1 MHz. On the same dish and band, TDM windows show a higher efficiency
  than FDM ones (the 100 cycle 11 windows: 1.049, 17 TDM windows, 16-84%
  1.030-1.097). Over the bands of at least three windows with both modes,
  alternately each band's median (its TDM windows divided by the factor)
  and the factor as the TDM windows' median over their band's give
  `tdm_efficiency`; it needs at least three such TDM windows (or
  `--min-windows`, if more) and otherwise keeps the base's.
- *Efficiency by band.* One Ruze curve per dish does not follow every
  band: each receiver band has its own optics, receiver and correlator
  losses. For each dish and each row of the receiver-temperature table, the
  median over the band's windows of their efficiency (as above, a TDM
  window's divided by `tdm_efficiency`) over the fitted curve at their
  frequency becomes that band's `efficiency_scale`.
  A band needs at least three windows (or `--min-windows`, if more) and
  otherwise takes 1; a dish without any such band gets no rows. A dish
  that keeps the base model's aperture (too few windows to fit it) keeps
  the base's `efficiency_scale` rows too, since they scale that curve.

**How the simulator applies it.** For each interferometric array
configuration (total power keeps the S/N-scaled noise) ALMASim computes, per
channel, the Tsys (receiver temperature from the model's table by
frequency, along the row's slope when it has one and never under 1 K, plus the sky; see `atmospheric_tsys`), the SEFD with the
dish's Ruze efficiency at the window's mean frequency (times its band's
`efficiency_scale`), and sigma from the
radiometer equation with the window's noise bandwidth, the simulator's
own integration time and eta_c (times `tdm_efficiency` when the window is
TDM: its native channels, the archive's resolution over the channels
averaged, are 7.8125 MHz or wider). Every visibility gets complex Gaussian noise of that
sigma, the source keeping its modelled flux, so the S/N is what a real
observation would reach. The exported MS's WEIGHT is
`1 / mean over channels of (sigma^2 s)` (s: the baseline's own noise scale,
see `antenna_ripple`), as the ALMA
pipeline's `statwt` sets it. Its two hands carry independent noise, XX = I + d
and YY = I - d, each at half the Stokes I weight. The difference d is drawn
like I's own noise: at each visibility's own sigma (its channel's Tsys, its
baseline's noise scale) and through the same channel kernel (see
`channel_correlation`). Each hand then has the noise level, channel profile,
channel correlation and antenna ripple of a real polarisation, and
(XX + YY) / 2 is I exactly.

Without `radiometer`, the noise is instead scaled to the run's target S/N
(from the archive's sensitivities; see
[Noise](noise.md#without-a-noise-model)), and only its shape across the
window follows Tsys.

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `receiver_temperature_k` | Trx by frequency: rows of `upper_ghz` (the row's upper edge, GHz; null for the last), `trx_k` (K) and `bands`, edges rising; a row may add `slope_k_per_ghz` and `center_ghz`, its temperature then being `trx_k + slope_k_per_ghz (nu - center_ghz)` across the row (no released model sets them) | 32 (band 1), 39 (2-3), 37 (4), 50 (5), 46 (6), 63 (7), 110 (8), 160 (9-10) | 17 (band 1), 33 (2-3), 34 (4), 47 (5), 42 (6), 65 (7), 122 (8), 105 (9), 230 (10) | 17 (band 1), 33 (2-3), 34 (4), 47 (5), 42 (6), 65 (7), 122 (8), 105 (9), 230 (10) | 17 (band 1), 33 (2-3), 34 (4), 47 (5), 42 (6), 65 (7), 122 (8), 105 (9), 230 (10) | 17 (band 1), 33 (2-3), 34 (4), 47 (5), 42 (6), 65 (7), 129 (8), 113 (9), 204 (10) | 17 (band 1), 33 (2-3), 34 (4), 47 (5), 42 (6), 65 (7), 129 (8), 113 (9), 204 (10) | 17 (band 1), 33 (2-3), 33 (4), 43 (5), 42 (6), 68 (7), 133 (8), 112 (9), 204 (10) | 17 (band 1), 33 (2-3), 33 (4), 43 (5), 42 (6), 68 (7), 133 (8), 112 (9), 204 (10) |
| `aperture` | Ruze parameters per dish: rows of `diameter_m`, `eta0` and `surface_rms_m` (another diameter takes the 12 m dish's) | 12 m: 0.76, 27 um; 7 m: 0.72, 24 um | 12 m: 0.744, 30 um; 7 m: 0.738, 24 um | 12 m: 0.735, 29 um; 7 m: 0.728, 25 um | 12 m: 0.735, 29 um; 7 m: 0.728, 25 um | 12 m: 0.734, 28 um; 7 m: 0.732, 26 um | 12 m: 0.734, 28 um; 7 m: 0.727, 15 um | 12 m: 0.731, 28 um; 7 m: 0.715, 16 um | 12 m: 0.731, 28 um; 7 m: 0.715, 16 um |
| `efficiency_scale` | factors on a dish's Ruze efficiency by frequency: rows of `diameter_m`, `upper_ghz` (as in `receiver_temperature_k`), `scale` and `bands`, edges rising per dish; a dish or frequency without a row takes 1 | not set | not set | 12 m: 0.935 (band 1), 0.995 (2-3), 1.024 (4), 0.995 (5), 1.006 (6), 1.007 (7), 1.002 (8), 1 (9-10); 7 m: 0.998 (2-3), 0.991 (6), 1 (others) | 12 m: 0.913 (band 1), 0.995 (2-3), 0.976 (4), 0.995 (5), 0.998 (6), 0.994 (7), 1.002 (8), 1 (9-10); 7 m: 0.998 (2-3), 0.991 (6), 1 (others) | 12 m: 0.914 (band 1), 0.995 (2-3), 0.976 (4), 0.993 (5), 0.995 (6), 0.988 (7), 1.043 (8), 0.955 (9), 0.988 (10); 7 m: 0.994 (2-3), 0.990 (6), 1 (others) | 12 m: 0.913 (band 1), 0.994 (2-3), 0.969 (4), 0.993 (5), 0.994 (6), 0.988 (7), 1.033 (8), 0.936 (9), 0.988 (10); 7 m: 0.992 (2-3), 0.949 (6), 1.026 (9), 0.644 (10), 1 (others) | 12 m: 0.933 (band 1), 0.999 (2-3), 0.977 (4), 0.990 (5), 0.996 (6), 0.988 (7), 1.035 (8), 0.925 (9), 0.988 (10); 7 m: 1 (band 1), 1.002 (2-3), 0.964 (4), 0.931 (5), 0.972 (6), 0.986 (7), 0.892 (8), 1.053 (9), 0.665 (10) | 12 m: 0.933 (band 1), 0.999 (2-3), 0.977 (4), 0.990 (5), 0.996 (6), 0.988 (7), 1.035 (8), 0.925 (9), 0.988 (10); 7 m: 1 (band 1), 1.002 (2-3), 0.964 (4), 0.931 (5), 0.972 (6), 0.986 (7), 0.892 (8), 1.053 (9), 0.665 (10) |
| `quantisation_efficiency`, `correlator_efficiency` | eta_c = their product | 0.96 x 0.88 | 0.96 x 0.88 | 0.96 x 0.88 | 0.96 x 0.88 | 0.96 x 0.88 | 0.96 x 0.88 | 0.96 x 0.88 | 0.96 x 0.88 |
| `tdm_efficiency` | a factor on eta_c for TDM windows (native channels of 7.8125 MHz or wider) | not set | not set | not set | 1.049 | 1.049 | 1.070 | 1.070 | 1.070 |
| `forward_efficiency` | eta_f, the fraction of the beam on the sky; set, Tsys follows the ALMA Technical Handbook's equations (see `atmospheric_tsys`), the receiver temperatures of bands 9 and 10 being double sideband | not set | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |

Left out, these take ALMA's values from
`interferometry/data/alma_radiometer.json`, which every run uses for Tsys.

### `atmospheric_tsys`: the atmosphere's lines in Tsys

**What it is.** Oxygen and water absorb and emit at particular frequencies
(oxygen at 60 and 118.75 GHz, water at 183, 325 and 448 GHz, oxygen again at
487 GHz). Near them the sky is hot and opaque, so Tsys, and the noise, rise
steeply. Receivers also pick up some signal from the *image band*, mirrored
about the local oscillator, whose lines then show too.

**How it shows in real data.** As a noise level that rises towards one edge
of a window, or peaks inside it, matching the Tsys spectrum in `SYSCAL`.

**How it is measured** (`noise extract`): the noise's shape across the
window, `thermal.channel_profile` = `var3(k) / scale`, and SYSCAL's Tsys
shape, `tsys.profile` = `Tsys(k)^2 / mean` (the noise *variance* follows
Tsys squared). On the 100 MADIV-16 windows the measured profile follows
SYSCAL's Tsys^2 to 3.7% rms, against 7.3% for a flat one.

**How it becomes the model's value.** It is a switch, with no parameter:
present in a model, it is on.

**How the simulator applies it.** Tsys comes from a table of CASA's ATM
model for the ALMA site (`interferometry/data/atm_chajnantor.npz`; CASA is not
needed to use it) at the run's PWV and the target's mean elevation over its
execution block's track (see [Execution blocks](simulation.md#execution-blocks)):

```
Tsys = (1 + g) exp(A tau) (Trx + Tsky + g Tsky_image)
```

with `A` the airmass, `tau` the zenith opacity, `g` the band's image-band
gain (0 for band 1, 0.1 for the sideband-separating bands 2 to 8, whose
rejection is about 10 dB, and 1 for the double-sideband bands 9 and 10) and
the image band one IF centre on the other side of the local oscillator, on
whichever side gives the lower Tsys. This is the form of the ALMA
Sensitivity Calculator's web application (Technical Handbook Eq. 9.7, with
the image band's own sky). With the `radiometer` component's
`forward_efficiency` eta_f, Tsys is instead the Handbook's Eq. 9.6 for
bands 1 to 8,

```
Tsys = exp(A tau) / eta_f (Trx + eta_f Tsky + (1 - eta_f) Tground)
```

and Eq. 9.5 for the double-sideband bands 9 and 10, both sidebands' sky and
ground and twice their double-sideband `Trx`:

```
Tsys = exp(A tau) / eta_f (2 Trx + eta_f (Tsky + Tsky_image) + (1 - eta_f) 2 Tground)
```

with the sky and the ground (270 K) as noise temperatures,
`T (h nu / k T) / (exp(h nu / k T) - 1)` (Eq. 9.4). On the 100 MADIV-16
windows, with eta_f = 0.95, the receiver temperatures that reproduce ALMA's
own Tsys are 18 K (band 1), 33 K (band 3), 33 K (band 4), 52 K (band 5),
43 K (band 6), 68 K (band 7), 122 K (band 8), 91 K (band 9) and 210 K
(band 10), each within 4% of the Handbook's Table 9.2 values (ALMA's worst
in each band) or below them. Off, the sky is a smooth function of
frequency instead, and Tsys is simply `Trx + Tsky`, with
`Tsky = Tground (1 - exp(-tau))` and
`tau = (0.005 + 0.0025 PWV) A (1 + nu / 400 GHz)` (PWV in mm).

### `receiver_ripple`: the receiver's ripple

**What it is.** A receiver's own temperature is not flat across its
intermediate-frequency band: it ripples smoothly by a few percent.

**How it shows in real data.** As the part of the noise's shape across a
window that SYSCAL's Tsys (measured at coarser resolution) does not follow.

**How it is measured** (`noise extract`, then `noise aggregate`): the ratio of
the measured noise profile to SYSCAL's Tsys^2 profile, 5% of the channels at
each edge left out, fitted with Legendre polynomials of order 1 to 4 (smooth
shapes, so the per-channel sampling noise stays out); the rms of that smooth
fit, halved (the profile is a variance, Tsys squared, so its ripple is twice
Tsys'), is one window's ripple. Windows with fewer than 32 channels or no
SYSCAL Tsys are skipped. The model's `rms` is the median over windows.

**How the simulator applies it.** Per array configuration, a random smooth
curve across the window, the sum of Legendre modes 1 to 4 with equal
expected power and expected rms `rms`, multiplies every channel's noise
sigma: `sigma(k) x (1 + ripple(k))`. It is drawn from the run's seed (its own
stream, `receiver`), so it is the same in every channel task.

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rms` | the ripple's rms, as a fraction of Tsys | 0.02 | 0.016 | 0.016 | 0.016 | 0.017 | 0.016 | 0.016 | 0.016 |

### `channel_correlation`: correlated neighbouring channels

**What it is.** ALMA's correlator smooths each spectrum with a Hanning window
before cutting it into channels. The noise of a channel then shares part of
its neighbours': the correlation of channels one apart is rho1 = 2/3 and two
apart rho2 = 1/6. When the correlator also averages N native channels into
each output channel, the correlation falls: 0.30, 0.115, 0.052 and 0.026 for
N = 2, 4, 8 and 16.

**How it shows in real data.** As spectra whose noise looks smoother than
white noise, and as images of neighbouring channels that are not
independent (the cube's adjacent-channel correlation).

**How it is measured** (`noise extract`): from the lag-1 and lag-2 channel
differences, which correlated noise makes smaller:

```
var_l(k) = mean |V(k) - V(k+l)|^2 / 4 x WEIGHT        (l = 1, 2)
rho_l    = 1 - mean(var_l) / mean(var3)
```

(`thermal.rho1`, `thermal.rho2`). Line channels, given with
`--line-channels` or found in the window's imaging log, are left out: there
the differences hold sky as well as noise.

**How it becomes the model's value.** The median of rho1 and rho2 over the
windows whose channels are native (rho1 above 0.5, i.e. not averaged). The
model holds the *native* correlation; the averaging of each simulated window
is applied on top.

**How the simulator applies it.** It first dilutes rho1 and rho2 over the
window's averaging N (from the archive's spectral resolution, unless
`average` sets it; see [Noise](noise.md#channels)), then builds a three-tap
kernel (c0, c1, c2) with unit norm whose output has those correlations
(rho1 = c0 c1 + c1 c2, rho2 = c0 c2): the symmetric (a, b, a) for native
channels (Hanning's (1, 2, 1) / sqrt(6)), and for averaged channels, whose
rho2 is 0 and whose rho1 no symmetric kernel gives on its own, the
moving-average kernel factored from the two (2 averaged channels: rho1 0.30,
rho2 0; 16: rho1 0.026). Each channel's noise is `c0 w(k-1) + c1 w(k) + c2 w(k+1)` from
white draws `w`, each keyed by its channel, so that channel tasks running
separately share their neighbours' draws. The exported MS's hands get the
same kernel: real correlators smooth each polarisation on its own, so
`noise extract`, which measures per hand, finds the model's rho1 and rho2 in
either one (window 61, native: rho1 0.666, the real one 0.69).

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rho1`, `rho2` | the native channels' noise correlation one and two apart | 2/3, 1/6 (Hanning) | 0.667, 0.166 (measured) | 0.667, 0.166 (measured) | 0.667, 0.166 (measured) | 0.667, 0.166 (measured) | 0.667, 0.167 (measured) | 0.667, 0.167 (measured) | 0.667, 0.167 (measured) |
| `average` | native channels per channel; 0: the window's own | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### `antenna_ripple`: each antenna's own noise shape

**What it is.** Each antenna has its own receiver and IF chain, so its noise
across the window has its own smooth shape, on top of the array's common
one. A baseline's noise variance is then the product of its two antennas'
shapes.

**How it shows in real data.** As antennas whose noise differs from what
their WEIGHT says by a few percent, differently in different channels, and
as heavier tails in the distribution of the visibility noise.

**How it is measured** (`noise extract`): for each antenna `a`, channel `k`
and hand `h`, the mean lag-3 variance `v(a, k, h)` over the baselines that
include that antenna. It is factored into an antenna term, a channel term and
what is left, `v = A(a, h) C(k, h) L(a, k, h)`, by five rounds of alternating
means (the antennas with at least half the typical amount of data, the
channels with more than 50 samples for every antenna). The leftover `L - 1`
is the antennas' own shape; its rms beyond what sampling alone gives (`sqrt(mean(1 / n))`, n the samples
per value) is `antenna_shape.excess_rms`, and the channel lag at which its
autocorrelation falls to half, times the channel width, is
`antenna_shape.half_width_mhz`. The shapes themselves, smoothed over 16
channels, are saved in `antenna.npz`.

**How it becomes the model's value.** The medians of `excess_rms` and
`half_width_mhz` over the windows wider than 1 GHz (narrow windows show only
finer structure).

**How the simulator applies it.** For each antenna, white draws across the
window's channels are smoothed by a Gaussian whose autocorrelation falls to
half at `scale_mhz` and scaled to rms `rms`: `g(a, k) = 1 + rms x smooth(k)`.
Each baseline's noise sigma is multiplied by `sqrt(g(i, k) g(j, k))`. The
rows' sigma carries the same factor, so WEIGHT follows each baseline's
ripple averaged over the window's channels, as `statwt`'s per-row weights do
on real data, but not its shape across them: that shape stays in the data
only, unweighted, as in real data. The exported hands carry it too, so
`noise extract` sees it per hand (window 61: `excess_rms` 0.022, the real
one 0.019). The same test checks that a simulated channel's noise variance
across its baselines splits into one term per antenna, its own `g`, with
nothing left over beyond the sampling, as on the real windows.

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rms` | fractional rms of an antenna's noise variance across the window | 0.02 | 0.030 | 0.030 | 0.030 | 0.033 | 0.036 | 0.033 | 0.033 |
| `scale_mhz` | frequency scale of the ripple (half-width of its autocorrelation) | 120 | 107 | 107 | 107 | 94 | 94 | 101 | 101 |

### `antenna_sefd`: each antenna's own noise level

**What it is.** Each antenna's system temperature and efficiency differ
from the other antennas', so its noise level (its SEFD) is its own across
the whole window. A baseline's noise variance is the product of its two
antennas' levels.

**How it shows in real data.** In WEIGHT, which ALMA's pipeline sets per row
from the data (`statwt`): the rows of a noisy antenna weigh less. With
natural weighting the image then has less noise than the mean visibility
noise gives, by `F = sqrt(N sum(w^2 v) / (sum w)^2 / mean v)`, w a row's
WEIGHT and v its noise variance. On five band 9 windows of the 12 m array
the antennas' levels differ by 8% to 27% and F is 0.92 to 0.99; F is lowest
where the levels differ most. A simulation without the spread has equal
weights and F = 1, so its image noise over the real one exceeds its
visibility noise over the real one by 1 / F.

**How it is measured** (`noise extract`): each baseline's mean lag-3
variance with WEIGHT left out (`|V(k + 3) - V(k)|^2 / 4`, both hands, the
channels and values the thermal noise keeps), the baselines between the
array's own dishes with at least 100 values, between antennas with at least
3 such baselines. The log of each baseline's
variance is fitted as `a_i + a_j + c` by least squares, the `a_i` averaging
to 0, and `antenna_noise.sefd_log_rms` is the rms of the `a_i`. A
baseline's mean holds thousands of values, so sampling adds little (0.01 on
a simulated window without the spread).

**How it becomes the model's value.** The median of `sefd_log_rms` over the
windows. `noise aggregate` adds the component when the base model has none.

**How the simulator applies it.** Each observation draws its antennas'
levels, `g(a) = exp(log_rms x N(0, 1))`, scaled so that the baselines' mean
`g(i) g(j)` is 1: the spread moves noise between baselines and keeps the
array's mean. Each baseline's noise sigma is multiplied by `sqrt(g(i) g(j))`,
on top of `antenna_ripple`'s shape when the model has both, and the rows'
sigma carries the same factor, so WEIGHT follows it.

| Parameter | Meaning | alma@1 to alma@6 | alma@7 and alma@8 |
| --- | --- | --- | --- |
| `log_rms` | rms of the natural log of an antenna's SEFD about the array's | not in the model | 0.104 |

### `antenna_gains`: what calibration leaves on each antenna

**What it is.** Calibration measures each antenna's gain (amplitude and
phase) on a calibrator and transfers it to the target. The transfer is not
perfect: each antenna keeps a small amplitude and phase error per scan.

**How it shows in real data.** On bright sources only (on faint ones the
thermal noise hides it): per scan, the data over the model is off by a
factor that belongs to each antenna, the same on all its baselines.

**How it is fitted** (`noise fit`): per scan, the bright groups' ratios are
split into antenna terms by least squares,

```
ln|r(i,j)| = a(i) + a(j)            arg r(i,j) = p(i) - p(j)
```

The rms of the antenna terms `a` (each scan's mean removed) is the
antennas' amplitude scatter, `ant_lnamp_rms`. The same is computed for a
reference (the clean model times the phase screens already fitted, plus
thermal noise; the `slow_phase` section below explains how references are
built), and the gain amplitude error is the excess in quadrature:

```
gain_amp_rms = sqrt(real ant_lnamp_rms^2 - reference ant_lnamp_rms^2)
```

It is fitted twice: once against the slow screen alone, and once more with
the fast screen too (its decorrelation also scatters the antennas'
amplitudes).

**How it becomes the model's value.** The median of `gain_amp_rms` over the
fitted windows whose cleaned continuum S/N (`continuum_snr` in `fit.json`,
the imaging task's `quality.json`) is at least 250 (`--bright-snr`). The
fit reads the errors off the data over the clean model, so on a faint
continuum the model's own errors and the solve's noise add to the antennas'
scatter: the fitted value is a few percent above an S/N of 250 and 10 to 50%
below 50, while the amplitude solutions of self-calibration on the bright
windows are 0.5 to 2%. The phase error is not fitted, so `phase_rms_deg` keeps the
base model's.

**How the simulator applies it.** For each run of an array configuration
(one per execution block) and each scan, each antenna draws an amplitude
`1 + N(0, amp_rms)` (clipped at 0) and a phase `N(0, phase_rms_deg)`. Every
visibility of baseline (i, j) in that scan
has its sky part multiplied by `g(i) conj(g(j))`; its noise and WEIGHT are
left as they are. The gains are what calibration leaves on the sky: in
calibrated data the noise is what the applied calibration makes it (and
`statwt` measures), so a residual error in the gains multiplies the sky
alone. Scaling the noise by `|g(i) g(j)|` too would spread the WEIGHTs
over a baseline's scans by some 35% (log rms, against 6-24% between a real
MS's rows, mostly between baselines), and natural weighting would bring
the image noise some 5% below what the visibilities' rms noise gives. The
draws come from the gains' own random stream.

**The residual bandpass** (`bandpass`, which no released model sets).
Bandpass calibration leaves each antenna a small complex ripple across
frequency, largest in band 1: about 1% in amplitude and 3 degrees in phase,
with a period of 25 MHz on the 12 m antennas and 40 MHz on the 7 m ones
(in the other bands under 0.2% and 0.5 degrees). Each row of `bandpass`
gives one dish size's ripple: its `period_mhz`, peak fractional `amp`, peak
`phase_deg`, and the highest frequency it applies to, `upper_ghz` (50 for
band 1). Each antenna of that dish takes the factor
`(1 + amp sin(2 pi f / P + alpha)) exp(i phase sin(2 pi f / P + beta))` at
each channel's frequency `f`, with its own `alpha` and `beta` drawn from a
stream of their own, so the other errors' draws do not depend on it; a
dish without a row, or a channel above its edge, takes 1. Like the gains,
it multiplies the sky part of baseline (i, j) by `b(i) conj(b(j))` and
leaves the noise and WEIGHT alone.

`noise fit` measures it (`bandpass` in `fit.json`). Over the whole
observation, each baseline's data over its clean model is summed per chunk
of channels (at most 4 MHz wide, at most 512 chunks), each row first turned
by its own phase across the window so that the atmosphere's phase does not
decorrelate the sums. Each baseline's chunks over its mean across them
leave what varies across frequency. A single baseline's chunk rarely has an
S/N much above 1, so per chunk the ratios are split into antenna terms by
weighted linear least squares (`Re - 1 = a_i + a_j`, `Im = p_i - p_j`, each
baseline weighted by the inverse of its noise variance), which pools each
antenna's baselines and stays unbiased at low S/N. The amplitude every
antenna shares in a chunk is the source's own spectrum, which the clean
model lacks, so it is removed, and so are each antenna's mean and slope
across the window (a residual delay or smooth bandpass, not a ripple). `amp_rms` and `phase_rms_deg` are what remains
beyond the same solve on thermal noise alone (`thermal_amp_rms`,
`thermal_phase_rms_deg`, per antenna and chunk), and `period_mhz` is where
the antennas' summed power spectrum, less the noise's, peaks. A window
needs at least 16 chunks and four antennas, and its thermal rms per antenna
and chunk must be under 0.1: only the brightest windows see a ripple of a
few tenths of a percent. `noise aggregate` sets a dish size's row when at
least three of its windows see a ripple: a period under 50 MHz (a longer
one is a smooth shape across the window, not a ripple) and an amplitude or
phase larger than the noise's own rms per antenna and chunk. The row takes
their median period, their median rms as a sine's peak
(`amp = sqrt(2) amp_rms`, and the same for the phase), and their highest
frequency as `upper_ghz`. In a model file:

```json
"antenna_gains": {"amp_rms": 0.138, "phase_rms_deg": 0.0, "bandpass": [
  {"diameter_m": 12.0, "upper_ghz": 50.0, "period_mhz": 25.0, "amp": 0.01, "phase_deg": 3.0},
  {"diameter_m": 7.0, "upper_ghz": 50.0, "period_mhz": 40.0, "amp": 0.01, "phase_deg": 3.0}]}
```

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `amp_rms` | fractional amplitude error per antenna and scan | 0.08 | 0.110 | 0.110 | 0.110 | 0.138 | 0.138 | 0.110 | 0.050 |
| `phase_rms_deg` | phase error per antenna and scan (degrees) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `bandpass` | each dish size's residual bandpass ripple: rows of `diameter_m`, `upper_ghz`, `period_mhz`, `amp`, `phase_deg` | - | - | - | - | - | - | - | - |

### `slow_phase`: the per-scan atmospheric phase

**What it is.** Water vapour slows the signal down. Over each antenna there
is a different amount of it, so each antenna sees an extra path length, and
the phase difference on a baseline grows with the antennas' separation (two
antennas close together look through nearly the same air). ALMA corrects it
with water-vapour radiometers and calibrator visits; what is left changes
from scan to scan. The extra path is a *turbulent screen*: its rms difference
between two points grows as separation^slope (5/6 for ideal Kolmogorov
turbulence) up to an outer scale of a few km.

**How it shows in real data.** On bright sources: the phase of data over
model, averaged over a scan, scatters more on long baselines than on short
ones, more than thermal noise explains.

**How it is fitted** (`noise fit`):

1. *The data.* Per bin of baseline length, the rms phase of the bright
   groups' ratios r, `phi_real(b)`.
2. *The references.* The same statistic for the clean model plus thermal
   noise only, `phi_thermal(b)`. It is built without reading the data again:
   a group's `sum w V conj(M)` for data `G M + noise` is
   `sum(G w |M|^2)` plus complex Gaussian noise with variance
   `kappa sum(w |M|^2)` in each part, where `kappa = 1 + 2 rho1 + 2 rho2`
   accounts for the channels' correlation (summing correlated channels adds
   less independent noise). With errors G drawn by the simulator's own
   engine for the window's real antennas, times and scans, the same gives
   references for any combination of components.
3. *A first guess.* The excess `sqrt(phi_real^2 - phi_thermal^2)` per bin,
   fitted with a power law in log-log, gives a trial strength P0.
4. *The fit through the engine.* For each slope on a grid (0.05, 0.2, ...,
   0.95) the engine draws its screen at strength P0 on the window's real
   antenna layout, and the simulated excess variance per bin is computed.
   Because the phase grows linearly with the screen's strength, the excess
   variance grows as its square: the real excess is fitted as
   `a x simulated excess`, by least squares over the bins, and the
   strength is `P0 sqrt(a)`. The slope that fits best is kept.

   Fitting through the engine matters: the engine's screens, on a 10 m grid
   with an outer scale, do not follow the nominal power law on very short or
   very long baselines, so a power law fitted to the data directly would
   give values the simulator would not reproduce. This way, the fitted value
   is what the simulator needs to make data like the real data.

At least three bins with 20 groups each are needed, or no slow phase is
fitted. A window with fewer than 20 bright groups in all is too faint for
any of the fits (`fit.json` says so in `notes`).

**How it becomes the model's value.** The medians of `path_um_1km` and
`slope` over the fitted windows.

**How the simulator applies it.** For each scan it draws a turbulent screen
(power spectrum `k^-(2 slope + 2)` with the outer scale, on 10 m pixels over
the array), scaled so its rms path difference 150 m apart is the power
law's there, `path_um_1km x 0.15^slope` microns, and reads each antenna's
extra path at its position. Further out the outer scale bends the screen
below that law: 1 km apart it realises 0.81 of `path_um_1km` at slope 0.35
(alma@2 to alma@8), 0.74 at 0.45 (alma@1), and 0.66 at 0.35 2 km apart, on
any array's extent. `path_um_1km` is the law's value at 1 km, not the
screen's; `noise fit` measures through the same screens, so the fitted value
gives the real data's phases all the same. The
phase of baseline (i, j) is `2 pi (path(i) - path(j)) / wavelength`, so it is larger
at higher frequencies, as in real data. It multiplies the sky part of the
visibilities, constant over the scan.

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `path_um_1km` | rms path difference of antennas 1 km apart on the screen's power law (microns) | 80 | 134 | 134 | 134 | 128 | 128 | 122 | 122 |
| `slope` | growth of the difference with separation | 0.45 | 0.35 | 0.35 | 0.35 | 0.35 | 0.35 | 0.35 | 0.35 |

### `fast_phase`: the atmospheric phase within a scan

**What it is.** The same water vapour also moves on time scales of seconds,
faster than calibration follows. Within a scan, the phase wanders around its
scan average.

**How it shows in real data.** On a bright source, a baseline's data over
the model, `x(t)` row by row, changes from one integration to the next by
more than its thermal noise, and the more so the further apart the two
integrations are, up to the time the phase stays coherent. The per-scan
phase, the gains and a model whose flux is a little off are the same all
scan long, so they leave that change alone.

**How it is fitted** (`noise fit`): a structure function in time. Over the
rows of the bright (baseline, scan) groups, every pair 1 to 20 integrations
apart gives `|x(t') - x(t)|^2` less its known thermal part
(`2 kappa (1 / den(t) + 1 / den(t'))`, `den` a row's weighted model power).
Pooled by baseline length and by time apart (1, 2, 3-4, 5-8, 9-14 and 15-20
integrations), weighted by the inverse of each pair's thermal variance, and
normalised by the groups' mean `|<x>|^2`, it is the phase's structure
function, measured even where single rows have an S/N well below 1. The
engine's fast screen, drawn on the same rows (of at most 8 scans spread
over the observation) at a starting strength of 100 um for each slope
(0.25, 0.5 and 0.75) and coherence time (5, 10, 20, 40 and 80 s), gives the
same cells. Their least-squares scale to the real cells
sets the strength, at the slope and coherence that fit best, refined once
at the strength found. A fast screen is kept only if that scale exceeds
three times its error.

**How it becomes the model's value.** The median `coherence_s` and the
median `slope` over the fitted windows. A window's strength and coherence
trade off (a slow screen needs more strength for the same change over a
few seconds), so each window's `path_um_1km` is first taken at the median
coherence with its phase change over 18.1 s (the simulator's usual sample)
kept, `P x sqrt((1 - exp(-18.1 / c)) / (1 - exp(-18.1 / c_median)))`, and the
median of those is the model's `path_um_1km`. Each dish size with at least
three fitted windows gets its own median in `dishes`: the 12 m antennas'
water vapour radiometers correct much of the in-scan path, and the 7 m
antennas have none. The in-scan phase is weather, so it differs from one
observation to the next more than its fits' errors: `log_spread` is the rms
of the windows' natural-log strengths about their dish's median (one degree
of freedom per dish taken out), with a bootstrap 16-84% interval in
`provenance.values`. The spread includes the fits' own errors (each strength
is at least three times its error, so they add at most about 0.3 in
quadrature).

**How the simulator applies it.** Per integration, a fresh turbulent screen,
blended with the previous one as `a x previous + sqrt(1 - a^2) x fresh` with
`a = exp(-dt / coherence_s)`, so the phase wanders with that coherence time.
Each antenna's mean over its scan is removed (that part is the slow phase's),
and the whole is scaled so the median antenna pair's rms path difference
follows `path_um_1km x (separation / 1 km)^slope`. Applied like the slow
phase, but changing integration by integration. Each observation (an array
configuration's run) takes its dishes' row of `dishes` (`path_um_1km` for a
dish without one) and, with `log_spread` set, multiplies it by
`exp(log_spread x z)`, `z` a standard normal draw from the observation's own
seeded stream: the same seed gives the same strength, and the other antenna
errors' draws do not depend on it. `noise validate` simulates a window that
has its own in-scan fit (`fit.json` beside its `window.json`) with that fit's
strength, slope and coherence instead.

**Frozen flow** (`wind_mps`; `alma@7` and `alma@8` set 8.5 m/s). The water vapour
layer is carried over the array by the wind more than it changes, so an
antenna's phase in time follows the screen in space along the wind. With
`wind_mps` set, each scan draws one turbulent screen, which moves over the
array at that speed in a direction each observation draws (from the
in-scan phase's own stream), and an antenna reads it at `x - v t`: its
structure function at a lag `tau` is the screen's at `v tau`, and
`coherence_s` does not apply. Each integration averages its phase over the
screen that passes in it: the screen is read at several instants per
integration (four per 10 m screen pixel the wind carries past, at most 64),
the integration's path is their mean, and each baseline's visibility is
lowered by `exp(-sigma^2 / 2)`, `sigma` the rms of its phase difference
across those instants at the channel's wavelength. This is the coherence
loss of averaging a Gaussian phase, and it grows with frequency, wind
speed and the integration's length. The path is scaled as the blended
screen's is (each antenna's scan mean removed, the median antenna pair's
rms path difference on the power law), and the within-integration spread
with it. `noise fit` also fits the frozen flow: at the blended screen's slope,
the engine's moving screen at each of 2, 4, 7, 10 and 15 m/s gives the same
structure-function cells, and the speed whose least-squares scale has the
smallest relative error is the window's `wind_mps`, refined once at the
strength found (`wind_path_um_1km`). `misfit` and `wind_misfit` (each fit's
strength error over its strength) say which screen follows the data better.
`noise aggregate` takes the fitted windows' median `wind_mps`.

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `path_um_1km` | rms path difference 1 km apart within a scan (microns) | 40 | 130 | 130 | 102 | 96 | 96 | 126 | 126 |
| `slope` | growth with separation | 0.3 | 0.275 | 0.275 | 0.5 | 0.625 | 0.625 | 0.75 | 0.75 |
| `coherence_s` | how long the in-scan phase stays coherent (s) | 10 | 10 | 10 | 20 | 30 | 30 | 20 | 20 |
| `dishes` | each dish size's own `path_um_1km` | - | - | - | - | 12 m: 68; 7 m: 224 | 12 m: 68; 7 m: 224 | 12 m: 64; 7 m: 363 | 12 m: 64; 7 m: 363 |
| `log_spread` | rms of the strength's natural log between observations | - | - | - | - | 0.91 | 0.91 | 0.82 | 0.82 |
| `wind_mps` | frozen flow: the screen's speed over the array (m/s); unset, the blended screen | - | - | - | - | - | - | 8.5 | 8.5 |

### `baseline_errors`: errors that do not close

**What it is.** Some errors belong to a baseline, not to an antenna: the
sky structure the clean model lacks, correlator effects. Because they do not
factor into antenna terms, calibration (including self-calibration) cannot
remove them. They limit how bright a source's surroundings can be imaged
cleanly (the *dynamic range*).

**How it shows in real data.** On bright sources, after the per-scan antenna
solve, the ratios still scatter: their *closure* residuals.

**How it is fitted** (`noise fit`): the rms of the antenna solve's residuals,
in amplitude (`nonclosing_lnamp_rms`) and phase (`nonclosing_phase_rms_deg`),
of the data, minus in quadrature those of the reference holding everything
else found (screens and gains, plus thermal noise):

```
baseline_amp_rms = sqrt(real nonclosing_lnamp_rms^2 - reference nonclosing_lnamp_rms^2)
```

**How it becomes the model's value.** The medians over the fitted windows.

**How the simulator applies it.** For each baseline and scan, a complex
factor `b = exp(N(0, amp_rms) + i N(0, phase_rms))`, with `phase_rms` the
`phase_rms_deg` in radians, from its own random stream. It multiplies only
each channel's *continuum* share of the source (`1 + f (b - 1)`, with `f`
the continuum's fraction in that channel), since what does not close in real data is mostly continuum structure; line
emission is left alone. An external sky model, whose continuum is not known
separately, takes it on all its emission.

**The instrument's own non-closing errors** (`instrumental_amp_rms`,
`instrumental_phase_rms_deg`; `alma@7` sets 0.132 and 1.4 degrees, `alma@8`
0.052 and 2.3 degrees). The
correlator and the antennas' differing bandpasses also leave errors that do
not factor, and those act on all the signal. Set, each baseline and scan
draws a second factor of the same form from a stream spawned from the
first one's (so the continuum term's draws stay as they are), and it
multiplies the whole visibility, line and continuum alike: a line-only
source then shows closure departures too, where the continuum term leaves
it closed.

**How the two are told apart** (`noise fit`, `line_nonclosing`). On a window
whose clean model has a line, the same antenna solve runs on the line
channels alone, against a reference with everything else found there. With
`f` the continuum's share of the line channels' model (`continuum_share`,
sum `w Re(M_c M*)` over sum `w |M|^2`), their non-closing variance is
`f^2 c^2 + i^2` and the whole window's (mostly continuum) `c^2 + i^2`, so

```
instrumental^2 = (line^2 - f^2 x window^2) / (1 - f^2)
```

for amplitude and phase alike. Above a share of 0.7 the two cannot be told
apart and the instrumental values are left out. `noise aggregate` takes the
windows' median `amp_rms` and `phase_rms_deg` over the windows whose cleaned
continuum S/N is at least 250 (`--bright-snr`): like the gain amplitude
error, the non-closing error of a fainter window holds its clean model's
errors. It takes the
median share `s` of each window's error that is the instrument's
(instrumental over the window's, at most 1) over the windows that tell it
apart and whose line channels hold at least 5% continuum (with less, the
window's signal may be the line itself, and the two errors are one): `instrumental_amp_rms` is `s` times the windows' median `amp_rms`, and
`amp_rms` keeps `sqrt(1 - s^2)` of it, so the continuum sees the windows'
median in quadrature (the same for the phase).

| Parameter | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `amp_rms` | fractional amplitude error per baseline and scan | 0.06 | 0.102 | 0.102 | 0.101 | 0.112 | 0.112 | 0.041 | 0.016 |
| `phase_rms_deg` | phase error per baseline and scan (degrees) | 2.5 | 1.8 | 1.8 | 1.6 | 1.5 | 1.5 | 1.2 | 2.1 |
| `instrumental_amp_rms`, `instrumental_phase_rms_deg` | the instrument's own non-closing error on all the signal (fraction, degrees) | - | - | - | - | - | - | 0.132, 1.4 | 0.052, 2.3 |

### `settings`

Not components, but values components share:

| Setting | Meaning | alma@1 | alma@2 | alma@3 | alma@4 | alma@5 | alma@6 | alma@7 | alma@8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `scan_length_s` | the length of a scan: gains, slow phase and baseline errors hold for one, and the exported MS numbers its scans by it; 0 (the default when left out) makes the whole observation one scan | 300 | 300 | 300 | 300 | 300 | 300 | 300 | 300 |
| `outer_scale_km` | the largest scale of the turbulent screens | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |


## A complete worked example: from real data to a released model

This example builds a new `alma` model from real ALMA windows, checks it,
and releases it. Every step runs on a Slurm cluster (`--backend slurm`); each
also runs on one machine without it. Each step's output is the next one's
input, all in one folder (`noise/` below). The numbers shown come from real
ALMA cycle 11 windows (those of the MADIV-16 study that `alma@1` was set
from).

### What you need

1. **Calibrated measurement sets** of the windows you want to learn from.
   `almasim products download --generate-calibrated-visibilities` produces
   them from the ALMA archive (`<uid>.ms.split.cal`; they keep `SYSCAL`).
2. **Their imaging**, made by ALMASim (`almasim image compute-parameters`
   and `almasim image image-from-ms ... --cube --uv-contsub`, then
   `almasim image clean-quality`). Each window's *imaging task* directory
   (for example `cubes/uid___A002_X114a61b_X31de.ms.split/SPW-31_FIELD-2/`)
   holds its clean models, residuals and `quality.json`. `noise fit` reads
   the clean models; `noise validate` compares the images.
3. **The archive rows** of the windows (`almasim metadata --save-csv
   rows.csv ...`), with a `name` column added that names each row's window.
   `noise validate` simulates each window from its row. `almasim noise
   windows` (below) writes them for an imaging run.
4. **python-casacore** (`pip install 'almasim[ms-casacore]'`), to read the
   MSs, and WSClean and CASA data for the imaging.

### The windows table

One row per window, as a CSV (`windows.csv`). Only `ms` and `spw` are
required; the other columns enable more of the chain:

| Column | Meaning | Used by |
| --- | --- | --- |
| `ms` | the calibrated MS | all |
| `spw` | its spectral window, in the MS's own numbering | all |
| `field` | the target field's id or name (default: every field) | all |
| `name` | the window's name (default: uid, spw and field) | all |
| `pwv` | the window's PWV (mm): its execution block's, or the archive's; empty for a 7 m array | aggregate (receiver temperatures), validate |
| `line_channels` | channels of line emission to leave out, `a~b;c` | extract |
| `task_log` | the imaging task's log, whose "lines in channels" gives them (with `--pipeline-line-free`, the pipeline's `cont.dat` line channels among them) | extract |
| `syscal_ms` | another MS to read SYSCAL from (default: `ms`) | extract |
| `task_dir` | the window's imaging task | fit, validate |

```
ms,spw,field,name,pwv,task_log,task_dir
/data/uid___A002_X114a61b_X31de.ms.split.cal,31,2,w81,1.1,/data/cubes/uid___A002_X114a61b_X31de.ms.split/SPW-31_FIELD-2.log,/data/cubes/uid___A002_X114a61b_X31de.ms.split/SPW-31_FIELD-2
/data/uid___A002_X11cd86f_X53c7.ms.split.cal,11,2,spt0441,0.6,...,...
```

`almasim noise windows` writes this table, and the archive rows `noise
validate` needs, from an ALMASim imaging run:

```
almasim noise windows imaging_parameters.csv --images cubes/ \
    --metadata results.csv --products products.csv \
    --qa0-report-root auxiliary/ --out noise/
```

It takes the windows of the parameters CSV that the run under `--images`
finished and `image clean-quality` assessed (their `quality.json`, which
`noise fit` and `validate` read; `--all-tasks` takes them all) and that are science targets
(`--all-fields`: calibrators too), each with its task folder and log. Each
window's archive row is its observation's row in the archive search
(`--metadata`), the row of the window's own source when the observation has
several. The resolved-products CSV (`--products`;
default: `*products*.csv` beside the search) links each MS's execution block
to its observation. Each window's `pwv` is its execution block's own, from
the block's QA0 report, when `--qa0-report-root` names the extracted
auxiliary deliveries (`<project>/science_goal.*/group.*/member.*/qa/`);
without it, it is the archive row's `PWV`, which is one block's of the whole
observing unit (on the 78 12 m MADIV-16 windows, 32 differ from their own
block's by more than 10%, by up to 3 mm). A 7 m array's windows have no
`pwv`: its antennas carry no water vapour radiometer, so its QA0 report has
none, and its archive row holds the PWV the observation was scheduled for. It writes `noise/windows.csv` and `noise/rows.csv` (the
archive rows, with a `name` column), and lists the windows it left out and
why. `--max-windows N` keeps the first N windows and `--names a,b` only the
named ones. The console's *Noise models* page runs it for you.

### Step 1: measure every window (`noise extract`)

```
almasim noise extract --windows windows.csv --out noise/ --backend slurm \
    --slurm-queue <partition> --slurm-workers 8
```

Each window becomes its own Slurm task. It writes
`noise/windows/<name>/window.json` and `antenna.npz`. Windows already
measured are skipped when you run it again (`--overwrite` measures them
again); failures are listed in `noise/failures.json` and do not stop the
others, and make the command exit with status 1 unless `--allow-partial` is
given and at least one window was measured.

It then reports what it measured, before any model is fitted, in three files
in `noise/`:

| file | what it holds |
|---|---|
| `extract_report.md` | every quantity of `window.json` with its unit, its meaning and its spread across the windows (median, 16–84% range, how many windows have it); one row of the main quantities per window; what could not be measured on each window and why; the windows that failed |
| `extract_measurements.csv` | every quantity of every window, one row per window, for a spreadsheet or pandas |
| `extract_report.json` | the report as data; the console's *Noise models* page shows it |

A profile across the window (`thermal.channel_profile`, `tsys.profile`) is
given as its rms about 1, the fractional spread of the noise or the Tsys
across the channels. The meanings and units come from the fields of
`WindowNoise` (`src/almasim/services/noise/measurements.py`), so the report
describes each quantity as the code measures it. The terminal shows the main
quantities across the windows:

```
Measured on 3 window(s) (median, 16-84% range):
  exposure.frequency_ghz           267.7  (111.7 - 329.7) GHz
  thermal.scale                    1.045  (1.042 - 1.216) ratio
  thermal.rho1                    0.2975  (0.112 - 0.5475) correlation
  visibility.unit_jy                2538  (1170 - 3048) Jy s^0.5 Hz^0.5
  visibility.efficiency            0.624  (0.5722 - 0.6729) fraction
  tsys.median_k                    133.7  (68.48 - 189) K
  ...
Report: noise/extract_report.md
```

`almasim noise report --out noise/` writes the three files again for any
extraction folder. Six real windows took 53 s
and 1.4 GB in all. Its `exposure` also records `resolution_hz`, the window's
`RESOLUTION` as its MS gives it, from which `noise validate` simulates the
window's own channel averaging, and `high_weight_fraction`, the share of its
values that are unflagged in rows whose WEIGHT exceeds 10^4, the most
`image image-from-ms --max-weight` images by default. Those are rows the
archive pipeline flagged and calibration left unflagged, with garbage
amplitudes; the image leaves them out, and `noise validate` simulates the
window without as much of its data. Where such rows are still flagged (all
of them on windows 2, 12 and 98), `flagged_fraction` counts them already,
and `high_weight_fraction` does not count them again.
Its `pads` list the window's antennas as `PAD:ANTENNA` (the MS's `STATION`
and `NAME`), the form of the archive's `antenna_arrays`, from which
`noise validate` observes the window with the MS's own array. Its
`antennas`, `baselines` and `pads` count only antennas with data the image
uses: an MS often lists antennas whose data are all flagged (up to 15 of
43 on the MADIV-16 windows), and the array that observed is the rest. Its
`flagged_fraction` and `high_weight_fraction` are measured on the baselines
between those antennas, so the simulated window, observed by the array
alone, misses only the data the array's own baselines miss. Each value in
them weighs as its row's integration time (`INTERVAL`), as its data do in
the image: an MS ends many subscans with a short dump (0.576 s against
2.016 s on the band 8 to 10 TDM windows) that the pipeline flags whole, and
the simulated window, whose dumps are all full, misses only the time those
dumps hold (on window X2b74 of band 9: 0.32 of its data, where counting each
value alike gives 0.40).

This is window 81 (band 6, 12 m), shortened:

```
{
  "name": "w81",
  "exposure": {
    "antennas": 43, "baselines": 903, "integrations": 55, "integration_s": 6.048,
    "time_on_source_s": 332.6, "channels": 240, "channel_width_hz": 7812500.0,
    "noise_bandwidth_hz": 8196777.3, "frequency_ghz": 267.73,
    "flagged_fraction": 0.0033, "high_weight_fraction": 0.0, "elevation_deg": 60.0,
    "pads": ["A001:DA63", "A008:DV17", ...]
  },
  "thermal": {
    "scale": 1.297,        // the noise is 1.3 x what WEIGHT says (in variance)
    "rho1": 0.025,         // channels averaged (N = 4 or more): nearly independent
    "rho2": -0.001,
    "channel_profile": [0.8727, 0.8727, 0.8727, 0.8639, ...]
  },
  "visibility": {
    "sigma_jy": 0.369,     // one Stokes I visibility (6 s, 7.8 MHz)
    "unit_jy": 2538.7,     // sigma x sqrt(t x w)
    "efficiency": 0.628    // aperture x correlator efficiency implied with Tsys
  },
  "tsys": {"median_k": 133.7, "profile": [0.8452, 0.8481, ...], "spectral_window": 23},
  "antenna_shape": {"excess_rms": 0.038, "half_width_mhz": 93.75, "antennas_used": 43},
  "antenna_noise": {"sefd_log_rms": 0.12, "antennas_used": 43, "baselines_used": 903}
}
```

### Step 2: fit the bright windows (`noise fit`)

```
almasim noise fit --windows windows.csv --out noise/ --backend slurm \
    --slurm-queue <partition> --slurm-memory 64GB
```

It needs Step 1's `window.json` (it reads the noise level and channel
correlation from it) and the `task_dir` column. It writes
`noise/windows/<name>/fit.json`; failures are listed in
`noise/failures-fit.json`. The noise-only references it compares with are
drawn `--realizations` times (3) from `--seed` (0); `--overwrite` fits
fitted windows again and `--allow-partial` is as in Step 1. Faint windows get a `fit.json` saying why nothing
was fitted. By default the clean model is the continuum model where the real
continuum image is above 5 sigma (widened by the beam) plus the cube model
in the line channels, inside the line mask (`--continuum-model`,
`--line-model` to change). Five bright windows took 47 minutes and up to
24 GB (most of it Sgr A, an 83 GB MS).

This is a band 7 window at 356 GHz with a line, shortened:

```
{
  "bright_groups": 7349,             // (baseline, scan) groups with S/N above 10
  "continuum_snr": 320.0,            // the imaging task's cleaned continuum peak over its noise
  "kappa": 2.66,                     // Hanning-correlated channels: 1 + 2 x 2/3 + 2 x 1/6
  "bins": [
    {"baseline_m": 13.9, "groups": 95,
     "phase_rms_deg": 10.7, "thermal_phase_rms_deg": 0.6,   // scatter beyond the noise's
     "lnamp_mean": 0.204, "thermal_lnamp_mean": -0.001},
    ...
  ],
  "slow_phase": {"path_um_1km": 136.8, "slope": 0.65, "bins": 10},
  "fast_phase": {"path_um_1km": 68.4, "slope": 0.5, "bins": 60, "coherence_s": 80.0,
                 "wind_mps": 2.0, "wind_path_um_1km": 83.8, "wind_misfit": 0.069},
  "gain_amp_rms": 0.060,
  "baseline_amp_rms": 0.101,
  "baseline_phase_rms_deg": 1.33,
  "bandpass": {"chunks": 480, "chunk_mhz": 3.9, "antennas": 38, "baselines": 703,
               "amp_rms": 0.031, "phase_rms_deg": 0.0,
               "thermal_amp_rms": 0.084, "thermal_phase_rms_deg": 4.7,
               "period_mhz": 144.2},  // a slow shape, not a 25 MHz ripple
  "line_nonclosing": {"groups": 7182, "continuum_share": 0.154,
                      "amp_rms": 0.110, "phase_rms_deg": 0.54,
                      "instrumental_amp_rms": 0.110, "instrumental_phase_rms_deg": 0.51}
}
```

### Step 3: build a candidate (`noise aggregate`)

```
almasim noise aggregate --out noise/ --from alma
```

It reads every `window.json` and `fit.json` under `noise/windows/` and writes
`noise/candidate.json` (`--output` to write it elsewhere; `--from` also
takes a fixed version, a site model or a file): `alma` (its newest version) with every value the
windows measure replaced by their median. It prints, for each value, the
median, the 16th-84th percentile range and how many windows it comes from,
and records the same in the candidate's `provenance.values`. A value fewer
than 3 windows measure (`--min-windows`) keeps `alma`'s, and
`provenance.notes` says so. The antenna amplitude error and the baseline
errors come from the windows with a cleaned continuum S/N of at least 250
(`--bright-snr`); a `fit.json` without `continuum_snr` does not count for
them. The candidate is named `alma-candidate`, version
`alma`'s + 1 (`--name`, `--version` to choose).

### Step 4: try the candidate

The candidate is an ordinary model file:

```
almasim noise show noise/candidate.json
almasim simulation --metadata-path rows.csv --row-idx 0 --output-dir try/ \
    --noise-model noise/candidate.json
```

You can also edit it by hand (the schema checks every change) and try that.

### Step 5: validate it against the real windows (`noise validate`)

```
almasim noise validate --model noise/candidate.json --windows windows.csv \
    --metadata rows.csv --measured noise/ --out noise/ --backend slurm \
    --wsclean-bin /path/to/wsclean --casa-data-root /path/to/casa-data
```

For each window, ALMASim simulates it from its archive row with the
candidate (a point source at the window's frequency, with its channels, up
to 1024 of them (the central ones), and their averaging as its MS gives them, one execution
block in samples as long as its MS's integrations). The simulation peaks at
about 0.3 GB per million visibilities, up to about 100 GB at the 300 million
a window is held to (see *The samples* below), so the Slurm workers take
128 GB by default (`--slurm-memory`). The source is as bright as the real image's continuum peak, so its
cleaning residuals are those of the real field (see below). ALMASim then
flags whole rows of the simulated MS, drawn at random, until it misses as
large a share of its data as the real image does: the window's
`flagged_fraction` plus its `high_weight_fraction`, at most 95%. The image
noise follows the data imaged, so a simulated window with all its data would
be quieter than the real one by the square root of the share it kept. It
measures the simulated MS with `noise extract`, leaving out the real
window's line channels as its measurement did (mapped onto the simulated
channels, which run in rising frequency where the MS may list them
falling; the channels are recorded in the window's `band.json`), in a process of its own
(the simulation wrote the MS with casatools, and python-casacore opening it
in the same process can abort with `free(): invalid pointer`), images it as
the real windows were imaged (`image compute-parameters`, `image image-from-ms
--cube --uv-contsub`, `image clean-quality`), and measures the residuals of
both images: their noise level, skew, kurtosis and 5-sigma tails, the area
of their noise's autocorrelation in beams, and in the cube the spread of the
channel noise and the correlation of neighbouring channels.

It also measures each window's noise with its sky cancelled, a jackknife
(`jk.sigma`). The real and the simulated window are each extracted as their
imaging extracted them (the same window and fields, rows over the maximum
WEIGHT left out), and every other integration of each baseline has its sign
flipped: whatever stays the same from one integration to the next, the sky,
cancels, while the noise and the correlation of its channels stay. The
result is imaged dirty over the whole band with that imaging task's own
continuum WSClean command (the same grid, weighting and field, no cleaning),
and `jk.sigma` is the robust noise of the image's inner part, where
`cont.sigma` is measured. The cleaned residual (`cont.sigma`) also carries
what cleaning leaves of the sky: calibration residue around a bright source
and emission the simulated point source does not have. On a bright field the
two residuals then differ by more than their noise, while their jackknifes
compare the noise alone, so the criteria judge the continuum on the
jackknife and report the cleaned residual's ratio beside it. All of it goes
under `noise/validation/<the model's sha256, 12 characters>/`, so validations
of different models never mix. Windows already validated are skipped on a
rerun (`--overwrite` validates them again), `--name` validates one window of
the table, `--seed` sets the simulations' seed, and the simulated MSs are
removed unless `--keep-ms` is given. Each window's imaging takes
`--num-cores` (8) and `--task-memory-gb` (40) and at most `--imaging-timeout`
seconds (10800). `--allow-partial` is as in Step 1. At the end (unless
`--no-judge`), `noise compare` writes
`comparison.json` and prints a table: per metric, the median of the
per-window ratio (simulated over real, for noise levels and correlation
areas) or difference (for shapes: kurtosis, channel spread, neighbour
correlation), its range, a paired Wilcoxon signed-rank p (is the difference
real, or chance?) and how many windows fall within 10%; then each criterion,
passed or failed, and the verdict. A window whose cleaned continuum diverged
on either side (WSClean stopped its clean for divergence: `image
clean-quality`'s `continuum.diverged`) has the diverged model in its residual,
not the noise. Its cleaned continuum metrics (`cont.*`) are left out,
`comparison.json` lists it under `diverged`, and its jackknife, imaged dirty,
is compared as usual. A cube stands a few diverged channels, its noise being
the median over the channels; with more than a fifth of its channel cleans
diverged on either side (`cube.diverged` over `cube.channels`) the window's
cube metrics (`cube.*`) are left out and `comparison.json` lists it under
`diverged_cubes`.

The default criteria:

| Check | Passes when |
| --- | --- |
| continuum, cube and visibility noise | each median ratio is within 5% of 1; the continuum's is the jackknifed noise (`jk.sigma`) when every window has it, the cleaned continuum's (`cont.sigma`) otherwise |
| simulated visibilities against their WEIGHT | the median `scale` is within 1% of 1 |
| those three noise levels | none differs at p below 0.01 (p needs six or more windows; the continuum's as above) |
| each band and array group | its median continuum noise ratio is within 10% of 1, or beyond it by no more than twice the median's standard error (groups of 3 or more windows; see below): the jackknifed noise (`jk.sigma`) when every window of the group has it, the cleaned continuum's (`cont.sigma`) otherwise; `group_metrics` in `comparison.json` names the one judged |

A group has few windows, and the windows of one band scatter by some 10 to
15% each, so a group's median is itself uncertain: the median of eight such
windows moves by about 6% from one set of windows to another. Each summary
in `comparison.json` therefore carries `median_error`, the median's standard
error from the windows' own scatter (1.2533 sigma / sqrt(n), sigma being
1.4826 times the median absolute deviation of the windows' log ratios, which
one window far off does not inflate; as a fraction of the median). A group
fails when its median is beyond the 10% by more than `group_sigma` (2) of
these errors, and its line shows the error and the number of windows:

```
  [pass] jk.sigma of band 6 7 m within 10%: 1.112 (+- 0.082, 8 windows)
```

This is `alma@1` validated on four real windows (band 3 and band 6 12 m, a
band 6 7 m one), 16 minutes in all:

```
alma@1: 4 window(s) compared
  cont.sigma                   ratio      +0.9965 (+0.912..+1.16), 2 within 10%
  cube.sigma_median            ratio      +1.026 (+0.892..+1.14), 1 within 10%
  visibility.unit_jy           ratio      +1.074 (+1.01..+1.28), 3 within 10%
  cont.corr_area_beams         ratio      +1.033 (+0.959..+1.13), 3 within 10%
  cube.kurtosis                difference +0.03 (-0.00686..+0.0794)
  cube.adjacent_corr           difference -0.01894 (-0.0558..-0.0162)
  ...
  [pass] cont.sigma median within 5%: 0.9965
  [pass] cube.sigma_median median within 5%: 1.026
  [FAIL] visibility.unit_jy median within 5%: 1.074
  [pass] simulated variance x WEIGHT within 1%: 0.9999
NOT PASSED
```

Read it as: the simulated images are as noisy as the real ones (continuum
1.00, cube 1.03 in the median), the simulated visibilities carry exactly the
noise their WEIGHT says (0.9999), but one simulated visibility is 7% noisier
than a real one, mostly because of the 7 m window (1.47; the 12 m ones are
0.96 to 1.08), so `alma@1` does not pass. With four windows no Wilcoxon p is
computed (it needs six); a real validation uses tens.

Thirteen choices keep the comparison fair, and one limit remains:

- *The source.* The simulated point source is as bright as the real image's
  continuum peak. A source as bright as the archive row's sensitivities
  make it is some 100 to 1000 times the continuum's noise, and its cleaning
  residuals, not the noise, then set the continuum's noise wherever the real
  field is faint (1.8 times the real noise in the median, up to 700 times,
  on 44 of 79 windows).
- *The lines.* The simulated source has no line: each channel keeps the
  continuum's share of the source. The sky models give a source a line
  hundreds of times a channel's noise, which the real field does not have.
  Its line mask is then larger than the real one's (1.5 to 5 times on two
  short 7 m tracks), and cleaning inside it down to 1 sigma diverges where
  a few antennas observe for minutes: 64 and 100% of those windows'
  channels with the line, 17 and 13% without it, their cube noise going
  from 6 times the real one's to within 5% of it.
- *The self-calibration.* A simulated window is self-calibrated with the
  rounds the real window's imaging applied (`image image-from-ms --selfcal`,
  read from the real task's log: its "self-calibration round" lines, when
  the log records that their gains were applied), and not at all where the
  real one was not. Self-calibration takes the calibration's residual gain
  errors out of a bright source's cleaned continuum, so a window
  self-calibrated on one side only compares two different images. On four
  windows with a continuum peak 700 to 2900 times the real noise, the
  simulated cleaned continuum (`cont.sigma`) goes from 1.8, 3.2, 3.4 and
  5.2 times the real one to 1.2, 1.8, 2.0 and 2.2 times, and its cube noise
  from 0.90 to 1.10 times the real one to 1.08 to 1.26 times.
- *The averaging.* Each window is simulated with its own channel averaging,
  from its MS's `RESOLUTION` (`exposure.resolution_hz`), not the archive
  row's: the row lists the whole observing unit's windows, whose averaging
  can differ from this one's.
- *The exposure.* Each window is observed as long as its MS, and by its
  MS's antennas: one execution block of the MS's time on source
  (`exposure.time_on_source_s`), by the antennas on the MS's pads
  (`exposure.pads`). The row's `Int.Time` is the whole observing unit's,
  often several blocks, and its antennas are the union over them, which
  can span several configurations and include the total-power antennas.
  Observing the row as it is would give a window up to five times the MS's
  time, and an array whose longest baselines reach twice the MS's: its
  pixels are then smaller, its cube has fewer channels and its images'
  noise is a third to a half of the real noise. A window measured without
  its pads takes `exposure.antennas` of the row's antennas, one per pad.
  A 12 m or 7 m MS can correlate the 12 m total-power dishes (PM antennas
  on the T70x pads) with its array; they keep their pad and lose the PM
  name, which would move them to a total-power observation of their own. A
  7 m MS's window is then one 7 m configuration of its pads, where the
  dishes on the total-power pads are 12 m: each of their baselines has its
  own two dishes' beam and noise
  ([Arrays of two dish sizes](interferometry.md#arrays-of-two-dish-sizes)).
  The window's visibility noise and efficiency are measured on the
  baselines between two of the array's own dishes, and the total-power
  dishes' on their baselines with them (`visibility.total_power`, in a 7 m
  or a 12 m MS). On 31 cycle 11 windows that correlate them (bands 1 to
  10), their efficiency follows the 12 m dishes' Ruze curve (a median
  surface of 28 um), the two band 10 windows below it (36 um).
- *The baselines.* The simulator samples its sky model's Fourier grid, and
  flags what falls beyond it: `|u| < 1 / (2 cell)`. The model has 256
  pixels across, so the row's field (the primary beam's) gives cells that
  reach about 1.4 km on a 12 m array. For a longer configuration the field
  shrinks until the grid reaches the array's longest baseline (with 5% to
  spare) at the window's top frequency, so every baseline the MS has is
  simulated; the source is a point at the centre, and the visibility noise
  does not depend on the model's field.
- *The track.* Each window is observed on its MS's track: the target's hour
  angle at the middle of its integrations (`exposure.hour_angle_h`), the
  span from the first to the last (`exposure.track_span_s`) and its scans
  (`exposure.scans`, runs of integrations without a gap longer than two
  integrations), so that its uv coverage, its elevation and with them its
  beam match the real window's. Cleaning removes more noise under a
  tighter coverage with stronger sidelobes: window 1's MS observes in ten
  scans over 57 minutes at 59.5° elevation, and observed instead in one
  stretch at transit (81°) its simulated continuum is cleaned to 0.71 of
  its dirty noise, the real one to 0.83. A window measured without a track is observed on one drawn as
  any run's (see [Execution blocks](simulation.md#execution-blocks)).
- *The samples.* Each window is simulated in samples as long as its MS's
  integrations (`exposure.integration_s`, 1 to 10 s on the MADIV-16
  windows), or the shortest whole multiple of that keeping it within 300
  million visibilities (samples x baselines x channels), about 100 GB at the
  simulator's peak. The jackknife alternates the MS's integrations, and how
  much of the sky it leaves depends on how far the in-scan phase moves from
  one integration to the next. In the simulator's own samples (18 s on most
  windows) the phase moves further, and a bright window's simulated
  jackknife keeps more of its source than the real one. Jackknife ratios in
  18 s samples and in the MS's own: w86 1.17 and 1.02 (6 s), w91 1.25 and
  1.07 (2 s), w23 (7 m) 1.17 and 1.00 (10 s), w52 (7 m, 6 s samples) 1.17
  and 1.08 (1 s); their visibility noise does not change.
- *The in-scan phase.* A window with its own in-scan fit (`fit.json` from
  `noise fit` beside its `window.json` under `--measured`) is simulated with
  that fit's `path_um_1km`, `slope` and `coherence_s`, not the model's dish
  strength and draw: the in-scan phase is that observation's weather, and
  on a bright window it sets how much of the source the jackknife keeps. A
  window without one takes the model's, as any simulation does.
- *The weather.* Each window is simulated through its own PWV (its `pwv`).
  A window without one, a 7 m array's, takes the PWV at which the model's
  Tsys at its frequency and elevation is ALMA's (its median SYSCAL Tsys):
  its Tsys then matches by construction, and the window tests the rest of
  the model. The archive row's PWV is a 7 m array's scheduled octile (on the
  MADIV-16 7 m windows 5.19 mm in band 3 and 1.80 mm in bands 5 and 6,
  against 0 to 6.3 mm and 0.1 to 2.4 mm that their SYSCAL implies), which
  would give them a Tsys 15 to 30% above ALMA's.
- *The cube's channel width.* `noise compare` compares the cube noise at the
  real cube's channel width: it scales the simulated `cube.sigma_median` by
  the square root of the simulated over the real cube's channel width (each
  the window's band over its cube's channels). Both cubes are capped at
  `--max-cube-gb`, and a real window imaged with a narrower field than
  ALMASim's (the primary beam's half-power width, about 1.15 lambda/D; the
  MADIV-16 cubes use 1.12 lambda/D) has fewer pixels, so the cap can give the
  simulated cube half the real one's channels (w51: 120 against 240) and a
  noise lower by the square root of 2.
- *The band.* A window with more than 1024 channels is simulated over its
  central 1024, and Tsys changes across a window: w94 (band 7, 3840
  channels) has an atmospheric line in its central 500 MHz, where the noise
  variance reaches 2.2 times the window's median. `noise compare` takes each
  metric to the real window's channels with the real Tsys spectrum
  (`tsys.profile`, Tsys squared per channel, which follows the noise
  variance and carries no sky), `v(k)`, over the simulated channels S and
  the window's channels W: the visibility noise (`visibility.unit_jy`) by
  sqrt(mean v over W / mean v over S), both without the line channels; the
  continuum noise (`cont.sigma` and `jk.sigma`) by sqrt((N_S / N_W) mean v
  over W / mean v over S), N the number of channels: an MS's WEIGHT is one
  per row, so a continuum image weighs its channels alike and its noise
  variance is their mean variance over their number. For a flat Tsys that is
  sqrt(1024 / 1920) (w99: noise higher by 1.37); the cube noise by sqrt(median v
  over W / median v over S). Without the real window's Tsys (no SYSCAL) or
  a `band.json`, Tsys counts as flat.
- *Each hand.* `noise extract` measures the simulated MS per hand, as the
  real one, and each simulated hand carries the model's channel correlation
  and antenna ripple (see `channel_correlation` and `antenna_ripple`).
- *Cleaning, the limit.* The continuum and cube are cleaned in two passes,
  the second in a mask of the first pass's emission. On a field with no
  line, that mask falls on noise peaks, so a change of a fraction of a
  percent in the data can move a window's cube noise by a few percent
  (window 61: a 0.5% change in the image moves its cube noise by 4.4%).
  Judge the medians over many windows, not one window.

Write other criteria to a JSON file and pass `--criteria file.json`. Its
keys are `noise_tolerance` (0.05), `weight_tolerance` (0.01), `min_p`
(0.01), `group_tolerance` (0.10), `group_sigma` (2; 0 judges a group's
median alone) and `checked` (the metrics whose p is
checked: the three noise levels, `jk.sigma` standing for the continuum's
as in the table above), for example
`{"noise_tolerance": 0.1, "checked": []}`. `noise compare` alone re-judges
what `noise validate` produced, with the same `--model`, `--windows`,
`--measured` and `--out` and an optional `--criteria`: it rewrites
`validation/<sha>/comparison.json` and exits with status 1 when the model
does not pass.

### Step 6: release it (`noise promote`)

```
almasim noise promote noise/candidate.json \
    --comparison noise/validation/<sha>/comparison.json
```

It refuses unless that comparison is of this very model (same SHA-256) and
passed. It writes `src/almasim/services/noise_model/models/alma-9.json` in
your ALMASim checkout (`--models-dir` to write elsewhere), the version being
the newest released one plus 1. You then open a pull request that adds it:
`alma` then means version 9, `alma@1` to `alma@8` stay available, the tests that pin
`alma`'s values are updated. The golden simulation runs one case through
`--noise-model alma@1`, so the noise components' code path is under the
gate and a new version leaves the golden products as they are; the pull
request is labelled `golden:supersede`, with a new golden baseline, when it
changes what that case or a run without a noise model produces.

With `--site` it goes to the site's models folder instead (see
[the team's own models](#the-teams-own-models)), under a name of its own
(`--name zwicky-alma`; `alma` is refused), and no pull request follows:
simulations can name it as soon as it is written. That is what the
console's *Release…* runs; the console never writes into the installed
package.

### All of it as one chain of jobs

```python
from almasim.jobs.pipeline import noise_model_from_windows, submit_pipeline
from almasim.jobs.profile import load_profile

steps = noise_model_from_windows(
    "noise/", "windows.csv", "rows.csv", validate=["--wsclean-bin", "/path/to/wsclean"]
)
submit_pipeline(steps, load_profile(), title="alma from cycle 11")
```

Extract, fit, aggregate and validate run as ALMASim jobs (Slurm jobs under
a cluster profile), each starting when the one before it succeeds; the
`extract`, `fit` and `validate` arguments add options to those steps, and
`base=` names the model the candidate starts from (`noise aggregate
--from`: `alma` by default, a fixed version such as `alma@7` or a site
model otherwise). The candidate is `candidate.json` in the folder.
Promotion stays a person's decision.

The console's *Noise models* page runs this chain for an imaging run, from
`noise windows` to `noise validate`, and shows the candidate and the
verdict ([console](console.md#noise-models)). Its `noise extract`, `noise
fit` and `noise validate` steps run with `--allow-partial`: a window that
fails is listed in the step's failures file and left out, and the step
fails only when every window does. Without the option, on the command line
too, one failed window makes the step exit with status 1.

## Adding a component

Suppose real data showed a slow drift of each antenna's amplitude through
the observation, and you want ALMASim to simulate it.

1. **Describe it** in `src/almasim/services/noise_model/components.py`: a
   class with its parameters (a bound and a description each) and
   `engine_fields`, which says what it sets on the simulator's
   `CorruptionModel`:

   ```python
   class AmplitudeDrift(NoiseComponent):
       """Each antenna's amplitude drifting through the observation."""

       rms: float = Field(ge=0, le=1, description="Fractional rms of the drift.")

       def engine_fields(self) -> dict[str, Any]:
           return {"amplitude_drift_rms": self.rms}
   ```

2. **Name it** in the same file, as a field of `Components`:
   `amplitude_drift: AmplitudeDrift | None = None`.
3. **Simulate it**: add `amplitude_drift_rms: float = 0.0` to
   `CorruptionModel` (`interferometry/corruptions.py`) and apply it where the
   antenna errors are drawn (`draw_antenna_corruptions`), from a random
   stream of its own spawned after the existing ones (`rng.spawn`), so it
   does not move the other components' draws.
4. **Measure it** (optional, but how a model gets its value): a statistic in
   `noise extract` or `noise fit`, and its reduction in `noise aggregate`.
5. Run `scripts/generate_noise_model_schema.py` and
   `scripts/generate_cli_reference.py`.

The schema, the checking of model files, `--noise-only` and
`--noise-without`, `noise show` and `noise components` follow from step 2. A
test checks that every component sets only `CorruptionModel` fields, and
none another component sets.


## When something goes wrong

| Message | Meaning, and what to do |
| --- | --- |
| `not a released model` / `no released noise model 'x'` | the name is not released and no such file exists; `almasim noise show` lists the released ones |
| `noise model 'alma' has no version n` | that version was never released; the message lists the ones that were |
| `unknown noise component(s) ...` | a misspelt component in `--noise-only`/`--noise-without`; `almasim noise components` lists them |
| `... has no component(s) ...` | the model does not hold that component (it was left out of its file) |
| `run noise extract first` (noise fit) | `fit` needs the window's `window.json`, made by `extract` for the same MS, spw and field |
| `too faint to fit` in `fit.json` | fewer than 20 bright (baseline, scan) groups: the window cannot show calibration residuals; its values come from other windows |
| `no in-scan phase above their noise` in `fit.json` | the structure function in time does not rise above its scatter: no fast phase from this window |
| `kept the base's` in a candidate's notes | fewer than `--min-windows` windows measured that value |
| `... did not pass its validation` (promote) | the comparison's failed checks are listed; fix the model, validate again |
| `the comparison is of ...` (promote) | the comparison was made for another model (or the candidate changed since); validate this one |
| `'alma' is a model ALMASim releases` (promote --site) | a team model takes a name of its own: `--name zwicky-alma` |
| `no site models folder` (promote --site) | set the profile's `[tools] noise_models` (or `ALMASIM_NOISE_MODELS`); `almasim update-shared` makes the shared install's |
| `almasim noise extract failed: ...` (validate) | measuring the simulated MS failed; the message ends with the extract's own error |


## Where the code is

| What | Where |
| --- | --- |
| model files, schema, selection | `src/almasim/services/noise_model/` |
| the simulator's corruptions, thermal noise and Tsys | `src/almasim/services/interferometry/corruptions.py`, `noise.py`, `atmosphere.py` |
| ALMA's radiometer data, the atmosphere table | `src/almasim/services/interferometry/data/alma_radiometer.json`, `atm_chajnantor.npz` |
| ALMA's channels (averaging, correlation, noise bandwidth) | `src/almasim/services/instrument/channels.py` |
| extract and its report, fit, aggregate, validate, compare, promote | `src/almasim/services/noise/` |
| the commands | `src/almasim/cli/noise.py` (`almasim noise ...`) |
