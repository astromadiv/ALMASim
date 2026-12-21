# Web console

`almasim serve` runs the web console for one user on a cluster's login
node: it serves the pages and API v2 on a private socket (or a port),
submits every command as a Slurm job (or, where the site profile says so,
runs it on its own machine), and follows the runs live. Each user starts
their own console; the runs live in run folders that a whole team can share.

## Getting started (on zwicky)

1. **Once:** use the shared install. Add to your `~/.bashrc` on the cluster:

   ```bash
   source /SKAO_data/cycle11/almasim/almasim.sh
   ```

   It puts `almasim` on your PATH and names the site profile. Check that
   everything a job needs is there (the checks run on a compute node):

   ```bash
   almasim doctor --slurm
   ```

2. **Start your console** on the login node, in a `tmux` or `screen` session
   so it outlives your SSH connection:

   ```bash
   almasim serve
   ```

   It prints an `ssh -L …` line and a link with your access token. Only you
   can open the console's socket, and only with that token.

3. **Open the tunnel** from your laptop with the printed line, e.g.

   ```bash
   ssh -N -L 8765:/home1/you/.almasim/serve.sock you@zwicky.login
   ```

   then open the printed link (`http://localhost:8765/?token=…`) in your
   browser. The token is kept as a cookie, so later visits need only
   `http://localhost:8765`. `almasim serve --status` shows the link again;
   `almasim serve --stop` stops the console (your jobs carry on).

4. **A first run:** *Run a command* → `doctor` → *Run*. It runs as a Slurm job;
   its page shows its log live, the batch script, and Slurm's accounting.
   *Archive*, *Imaging*, *Noise models* and *Simulate* lead through the
   usual work: search and download observations, image MeasurementSets,
   learn a noise model from them, simulate observations.

### With Open OnDemand

Where the site runs Open OnDemand, the console can also start from the
portal as an interactive app: a small Slurm job of yours on a compute node
(`almasim serve --managed`), opened with the session's *Connect* button,
with no tunnel. The app and its installation notes are in
[`ood/almasim`](https://github.com/astromadiv/ALMASim/tree/main/ood/almasim).

### Where results go

- Each run has a **run folder** under the runs root
  (`/SKAO_data/cycle11/almasim-runs/<day>/<run id>/`): its command line
  (`job.json`), batch script, logs and status. *Files* on its job page lists
  it; *Products* opens it.
- A command's own outputs go where its options say: the output folder you
  give *Imaging*, the destination and MeasurementSets folder you give
  *Archive*. *Simulate* keeps each
  simulation's FITS products in its run folder (`outputs/`) unless you choose
  another folder.
- The terminal sees the same runs: `almasim jobs list`, `almasim jobs logs -f
  <run>`, `almasim submit …` ([Runs from the terminal](#runs-from-the-terminal)).

## The pages

Every page shows the live count of your active jobs in its header. Whatever a
page starts is an ordinary run: it has a job page, it is listed in *Jobs*,
and `almasim jobs` sees it too.

### Home

What is running now, your latest runs, how busy the cluster's partitions
are, and what the rest of your team ran lately (read only).

![Home](images/console/home.png)

### Run a command

Every `almasim` command, as a form built from the command's own options:
the required inputs first, the rest folded by topic. Folders and files have
a *Browse…* picker. *Cluster* sets the Slurm resources (or, where the site
profile allows it, runs a short command on the console's own machine). The
form checks the command line as you type, and *Run* submits it.

![Run a command](images/console/run.png)

### Jobs and a job's page

*Jobs* lists your runs, or the team's, by state, with a search over
commands, ids and paths. A job's page follows the run live: its log
(`stdout.log`, `stderr.log`), the parameters it ran with, the batch script,
the files in its run folder, and Slurm's accounting once it ends. From there
you can cancel it, run it again, edit and run it, or delete a finished run of
yours.

A running job with Dask workers on Slurm (imaging, the archive's unpacking
and calibration) gets a *Dask dashboard* button: it opens the dashboard of
the job's Dask scheduler (tasks, workers, memory) in a new tab. The console
relays it, so it works through the same SSH tunnel or portal as the console
itself; there is no port of its own to forward. The scheduler serves it on a
free port of its node and notes where in the run folder (`dashboard.json`);
the button appears once that note is there and goes when the run ends. Jobs
need bokeh in their Python for it (the `dashboard` extra, part of the shared
install; `almasim doctor` says when it is missing).

![Jobs](images/console/jobs.png)

![A job](images/console/job.png)

### Archive

Search the ALMA archive (with the filters of `almasim metadata`: project,
source, band, science keyword and more), tick observations, find their
products, and download them, raw or calibrated, to a data folder: `data/` in
the first storage folder unless you choose another. Each step is a job. The
ticked rows can go straight to *Simulate* instead. Unpacked and calibrated
MeasurementSets go into their member folders of the ALMA delivery tree under
the destination (`raw/`, `calibrated/`), which `ous_index.csv` indexes
([The delivery tree](downloads.md#the-delivery-tree)); a *Separate
MeasurementSets folder* gets them in its `raw_ms/` and `calibrated_ms/`
instead.

To download single files, such as only the cleaned `*.pbcor.fits` images,
tick *List the files inside each archive* before finding the products: the
product list then has one row per file inside each product and auxiliary tar.
*Only files named* and *Except files named* take comma-separated name
patterns, and the page counts the files and bytes they pick before you start
the download. The files go in the ALMA delivery tree under the destination,
`<project>/science_goal.*/group.*/member.*/product/` and the member's other
folders ([Choosing single files](downloads.md#choosing-single-files)).
With *With each \*.pbcor.fits image, its primary beam …* ticked (the
default), each picked pbcor image brings its primary beam, counted in the
files and bytes, and the download writes the image before primary-beam
correction next to them
([Primary beams and the images before correction](downloads.md#primary-beams-and-the-images-before-correction)).

![Archive](images/console/archive.png)

### Simulate

Pick observations from a metadata CSV (an archive search, or any
`almasim metadata` CSV), choose a sky model and the simulation options, and
start one job per observation. As you choose, the page estimates each
simulation's cube and the disk space its outputs take, and says what each
job will ask Slurm for.

*Noise* chooses the [noise model](noise_models.md): none (white thermal
noise only, the default), a released one (ALMASim's `alma` versions and the
team's own, from the shared install's `noise-models/` folder), or a model
file. For a released model it says what the model was measured on and lists
its components, one tick each: untick one to simulate without it (the page
writes `--noise-only` or `--noise-without`, whichever is shorter).

To simulate your own sky models, give a *Sky-model cubes* path beside the
metadata CSV: a cube, or a folder of them (an imaging run's gives each
window's `wsclean-cube-model.fits`). The page ticks the rows of the
observations the cubes show, lists each cube with its size, centre frequency,
channel width and pixel, and runs one simulation per cube of a ticked row on
the cube's own grid; see [external sky models](skymodels.md#external-sky-models).

![Simulate](images/console/simulate.png)

### Imaging

Image calibrated MeasurementSets with WSClean: the console works out the
imaging parameters of each spectral window, images them all in one Slurm
driver with its own workers, follows the windows as they finish, and then
measures how well each was cleaned. The folder to image starts as the
delivery tree of your last archive download that calibrated (or its separate
`calibrated_ms/`), and the output folder is yours to choose; the tree's root
puts each image in its member's `images/` folder. While the imaging runs, *Dask dashboard*
shows its workers at work. Every image's FITS header names its project,
science goal, group and member OUS, from the `ous_index.csv` of that
download, and the WSClean commands that made it
([Provenance in the FITS headers](imaging.md#provenance-in-the-fits-headers)).

![Imaging](images/console/imaging.png)

### Noise models

Learn a noise model from real data. The page starts from your latest
imaging run and archive search: *List the windows* runs `almasim noise
windows`, which keeps the windows the imaging finished that are science
targets and links each to its archive row. Tick the windows to learn from,
choose the model to start from (`alma` by default) and an output folder,
and the page runs `noise extract`, `fit`, `aggregate` and `validate` as a
chain of jobs, each after the one before. A window that fails a step is
listed there and left out of the rest; a step fails only when all its
windows do. Once the windows are measured, *Measured noise* shows what
`noise extract` found on them, before any model is fitted: each quantity's
median over the windows and their 16–84% range, its unit and what it means,
grouped as in `window.json` (exposure, thermal noise against WEIGHT, one
visibility's noise, Tsys, each antenna's noise shape and level), with the path of the
full report (`extract_report.md`). When the chain ends, the page shows the candidate's values (the
median over the windows and their 16–84% range, and the values it kept from
the base model) and the validation's verdict, metric by metric. *Use in
Simulate* opens *Simulate* with the candidate as the noise model. A
candidate whose validation passed can be released for the whole team:
give it a name of its own (`zwicky-alma`, never `alma`; an existing team
model's name makes the next version of it) and *Release…* runs `almasim
noise promote --site`, which writes it into the site's models folder with
who released it and when. *Simulate* then lists it (`zwicky-alma@1`) for
everyone. See [noise models](noise_models.md) for what each step measures.

![Noise models](images/console/noise.png)

### Products

Browse the data roots and run folders, open up to three images or cubes side
by side (the views pan and zoom together), read their FITS headers and the
cleaning quality. *map* integrates a cube into a 2D map, and the Wiener pair
reconstructs a simulated observation. Both run as jobs and open here when
done.

![Products](images/console/products.png)

### Settings

Where runs go and what they ask Slurm for: the profile in effect, the site's
profile, and your own (TOML, edited here), which adds to the site's and wins
where both say something.

The screenshots come from the console the end-to-end tests drive
(`frontend/e2e/screenshots.spec.ts`), where every command is an instant
stand-in.

## Runs

A run is one `almasim` command line submitted as a job, by the console, by
`almasim submit` or by the [MCP server](mcp.md). All three plan it with the
same policy and write the same run folder.

### Where a run runs

Each run has an executor:

- `slurm` (the default): a Slurm batch job (`sbatch`), followed with `squeue`
  and `sacct`.
- `server`: a process on the machine the console (or `almasim submit`) runs
  on, for a machine without Slurm or for the commands that need the internet
  on a cluster whose compute nodes have none. At most two server runs of a
  user run at a time and the rest wait as queued; each runs under `nice` and
  `ionice`, in a session of its own, so stopping or restarting the console
  does not stop it. Of the resources it takes only the CPU count.

The profile chooses: `executor = "server"` at its top sends every command
there, `[commands."<name>"] executor = "server"` one command
([Profiles](#profiles)).

### What the job adds to the command line

The command line a run records (`job.json`, the job page's *Parameters*) is
the one given plus what the cluster needs, where the caller gave no value of
their own:

| Added | For | When |
| --- | --- | --- |
| `--backend slurm` | `visibilities unpack`, `visibilities calibrate`, `image image-from-ms`, `noise extract`, `noise fit`, `noise validate`, and a `products download` that extracts, unpacks or calibrates | the run is on Slurm: its job is then a small driver whose tasks go to Slurm workers of their own |
| `--slurm-queue`, `--slurm-project` | the same commands, on the Slurm backend | the profile's `[slurm]` names a partition, an account |
| `--slurm-queue` | `predict` | the profile names a partition |
| `--casa-data-root` | `products download`, `visibilities unpack`, `visibilities calibrate`, `image image-from-ms`, `noise validate`, and a `simulation` with `--ms-export` | the profile's `[tools] casa_data` is set |
| `--skip-casa-data-update` | `products download`, `visibilities unpack`, `visibilities calibrate` | the run is on Slurm |
| `--wsclean-bin` | `image image-from-ms`, `clean`, `noise validate` | the profile's `[tools] wsclean` is set |
| `--yes` | `metadata`, `products download` | always: a job has no terminal to answer a confirmation |
| `--site` | `noise promote` | always; a `--models-dir` is refused, so a run releases a model into the site's folder only |

Then come the profile's own `args` for the command. An option the caller
gave is never changed.

### The run folder

`<runs root>/<yyyy-mm-dd>/<run id>/`: the day is the run's creation day in
UTC, and the id is a 26-character ULID, so ids sort by creation time. The
last 10 characters are the short id the listings show.

| File | What it holds |
| --- | --- |
| `job.json` | the manifest: command line, executor, resources, owner, title, the runs it waits for, its Slurm job id |
| `status.json` | written by the job itself: when and on which host the command started, when it ended, its exit code and the signal that stopped it |
| `stdout.log`, `stderr.log` | the command's output |
| `job.sbatch`, `slurm.out` | a Slurm run's batch script and `sbatch`'s own output |
| `server.pid`, `server.out` | a server run's process and its wrapper's own output |
| `dashboard.json` | where the run's Dask dashboard is, while it serves one |

`{run_dir}` in an argument stands for the run folder and is filled in when
the job runs (`--save-csv {run_dir}/results.csv`); the command also has it as
`$ALMASIM_RUN_DIR`. The manifest keeps the placeholder, so a run started again
writes into its own new folder.

### The states of a run

| State | Meaning |
| --- | --- |
| `pending` | recorded, not submitted: it waits for an earlier run |
| `queued` | submitted, not started |
| `running` | its command started |
| `succeeded` | the command exited 0 |
| `failed` | the command exited with another code |
| `cancelled` | stopped by its owner (the job records the signal), or never started because an earlier run did not succeed |
| `lost` | it ended without reporting how: a node failure, or a kill for memory |

### Runs that wait for runs

A run can wait for others (`almasim submit --after`, the console's chains
such as *Noise models*). A Slurm run after Slurm runs is submitted at once
with an `afterok` dependency; any other waits as `pending` and is submitted
when the runs it waits for have succeeded. When one of them fails or is
cancelled, the waiting run becomes `cancelled`, with the reason "an earlier
step did not succeed".

## Runs from the terminal

`almasim submit` and `almasim jobs` work on the same runs as the console,
with the same profile.

```bash
almasim submit --cpus 8 --memory 32G --time 06:00:00 --title "X6a cubes" \
  image image-from-ms params.csv out --cube
```

The options before the command are the job's; everything from the command's
name on is the command line.

| `almasim submit` option | What it sets |
| --- | --- |
| `--partition`, `--account`, `--cpus`, `--memory`, `--time` | the Slurm resources, over the profile's for the command (without either: 1 CPU, `4G`, `02:00:00`) |
| `--title` | a name for the run |
| `--after <run>` | start only when that run has succeeded; repeatable |
| `--wait` | wait for the run to end; exit 1 unless it succeeded |
| `--profile` | a user profile other than `$ALMASIM_PROFILE` |

It prints the run's short id, its Slurm job or "the server node", and its
folder.

| Command | What it does |
| --- | --- |
| `almasim jobs list` | your runs, newest first (`--limit`, 20 by default); `--all` adds the team's |
| `almasim jobs show <run>` | one run: command, state and its reason, executor and Slurm job, resources, host, exit code, folder |
| `almasim jobs logs <run>` | its `stdout.log`; `--stderr` for `stderr.log`, `-f` to follow until it ends |
| `almasim jobs cancel <run>` | stops a run of yours that has not ended |
| `almasim jobs delete <run>` | removes the folder of a run of yours that has ended (it asks first; `--yes` does not) |
| `almasim jobs resubmit <run>` | a new run with the same command line and resources |

`<run>` is a run's id, or at least 4 characters from its start or its end,
as long as they name one run.

## Profiles

A profile says where runs go and what they run with. It is TOML, in two
files that add up:

- the **site profile**, named by `ALMASIM_SITE_PROFILE` (the shared install's
  `almasim.sh` sets it): what every user shares;
- the **user profile**, `$ALMASIM_PROFILE` or
  `~/.config/almasim/almasim.toml` (the console's *Settings* page edits it):
  optional, unless it is named.

Tables merge key by key and the user's value wins; a list replaces the
site's. An unknown key is an error, so a misspelt one never falls back to a
default. Without either file the built-in defaults apply.

```toml
runs_root = "/SKAO_data/cycle11/almasim-runs"
roots = ["/SKAO_data/cycle11", "~"]
executor = "slurm"

[python]
executable = "/SKAO_data/cycle11/almasim/env/bin/python"
setup = ["export OPENBLAS_NUM_THREADS=1"]

[tools]
wsclean = "/path/to/bin/wsclean"
casa_data = "/SKAO_data/cycle11/.casa-data"
noise_models = "/SKAO_data/cycle11/almasim/noise-models"

[slurm]
partition = "zwickyA-CPU"
account = ""

[slurm.partitions.zwickyA-CPU]
cpus = 96
memory = "770G"

[commands."image image-from-ms"]
cpus = 4
memory = "16G"
time = "2-00:00:00"
```

| Key | Meaning | Default |
| --- | --- | --- |
| `runs_root` | where run folders are made | `~/almasim-runs` |
| `roots` | the folders the console's file browser and *Products* may open and write in, with the runs root | `["~"]` |
| `executor` | `slurm` or `server`, for every command whose own table names none | `slurm` |
| `[python] executable` | the Python that runs jobs | the one that submits |
| `[python] setup` | shell lines a Slurm job runs first | none |
| `[tools] wsclean` | the WSClean binary jobs use | `wsclean` on the PATH |
| `[tools] casa_data` | the CASA data folder jobs use | none |
| `[tools] noise_models` | the folder of the team's own [noise models](noise_models.md#the-teams-own-models) | none |
| `[slurm] partition`, `account` | the partition and account of a job that names none; `""` is none | Slurm's own |
| `[slurm.partitions.<name>] cpus`, `memory`, `max_time` | what one node of a partition offers: the limits the console's resource panel shows | none |
| `[commands."<name>"] executor`, `partition`, `cpus`, `memory`, `time` | where one command runs and what it asks for | the above, 1 CPU, `4G`, `02:00:00` |
| `[commands."<name>"] args` | options added to that command's line | none |

`<name>` is the command as the [CLI reference](cli.md) names it, without
`almasim`: `"image image-from-ms"`, `simulation`, `metadata`.

Two profiles ship as examples in
[`examples/site-profiles`](https://github.com/astromadiv/ALMASim/tree/main/examples/site-profiles):
`zwicky.toml`, a Slurm cluster's (the shared install's template), and
`laptop.toml`, a machine without Slurm, where every command runs with the
server executor:

```bash
ALMASIM_SITE_PROFILE=examples/site-profiles/laptop.toml almasim serve
```

### Checking a profile

`almasim doctor` reads the profile and checks, in this order:

| Check | Passes when | Failing |
| --- | --- | --- |
| `profile` | always: it names the files read | |
| `runs root` | it can be made and written in; says whether it is group-shared (setgid) | fails |
| `roots` | every root is a folder | fails |
| `python` | the job Python is executable and imports almasim | fails |
| `casatools` | it imports in the job Python | warns |
| `casacore` | python-casacore imports (the `ms-casacore` extra) | warns |
| `dashboard` | bokeh imports (the `dashboard` extra) | warns |
| `wsclean` | the profile's WSClean, or the one on the PATH, answers `--version` | warns |
| `casa data` | `[tools] casa_data` is set and is a folder | warns |
| `slurm` | `sbatch`, `squeue`, `sacct` and `scancel` are on the PATH; it lists the partitions | fails |
| `partitions` | every partition the profile names exists on the cluster | fails |

It exits 1 when a check that fails (not one that warns) does not pass.
`almasim doctor --slurm` runs the same checks on a compute node, through
`srun` with 2 CPUs, 4 GB and 10 minutes on the profile's partition.
`--site-profile` and `--profile` check other files than the environment's.

## The console server

`almasim serve` takes:

| Option or variable | Meaning |
| --- | --- |
| `--port <n>` | listen on `127.0.0.1:<n>` instead of the private socket `~/.almasim/serve.sock` |
| `--base-path <prefix>`, `ALMASIM_BASE_PATH` | serve under a URL prefix, for a reverse proxy that passes it on (Open OnDemand's `/node/<host>/<port>`) |
| `--managed` | started and stopped by a portal: needs `--port`, keeps no record in `~/.almasim`, so `--status` and `--stop` do not see it, and a user can run several |
| `--status`, `--stop` | show the running console's link; stop it |
| `ALMASIM_TOKEN` | the access token, at least 16 characters, instead of a new random one (a console in a container) |
| `ALMASIM_SERVE_HOST` | the address `--port` listens on instead of `127.0.0.1` (a container) |
| `ALMASIM_WEB_DIR` | a built web app to serve instead of the packaged one |

Without `--managed` a user runs one console: a second `almasim serve` prints
the running one's link and exits 1.

Every request needs the token. The printed link carries it once and trades
it for a cookie; a program sends it as `Authorization: Bearer <token>`.

### The API

The pages use the console's own API, under `/api/v2`, with its OpenAPI
description at `/api/docs`.

| Routes | What they do |
| --- | --- |
| `commands`, `commands/validate` | every command with its options, as the forms show them; a command line checked by the CLI's own parser |
| `jobs` | submit, list, show, cancel, resubmit and delete runs; a run's log by pages, its Slurm accounting, and the relay to its Dask dashboard (`jobs/<id>/dashboard/`) |
| `files` | the roots, a folder's listing and free space, a new folder, text, CSV and JSON files by pages, a FITS header and one plane of an image or cube, a download |
| `cluster` | the partitions, how busy they are and your own queue |
| `simulation/estimate`, `simulation/cubes` | a simulation's cube size and disk space; the sky-model cubes under a path |
| `noise-models` | the released noise models, ALMASim's and the team's |
| `profile` | the site and user profiles and what they add up to; `PUT profile/user` replaces the user's |
| `events` | a stream of run changes, which keeps the pages live |
| `health` | whether the console answers |

## A shared runs folder

A team sees each other's runs when the site profile names one runs root
for everyone:

```toml
# the site profile (ALMASIM_SITE_PROFILE), e.g. examples/site-profiles/zwicky.toml
runs_root = "/SKAO_data/cycle11/almasim-runs"
```

Every run is a folder `<runs root>/<day>/<run id>/` holding its manifest
(`job.json`), its status, its batch script and its logs. Each user's
console and `almasim jobs list --all` read every folder there:

- everyone **sees** every run: the Jobs page's *Team* view, and the team
  runs on the home page;
- only a run's **owner** (the user who submitted it) may cancel or delete
  it; the others get a refusal naming the owner (`almasim jobs cancel|delete`
  say the same). Anyone may start a copy of it as their own run (*Edit and
  run* on its page);
- deleting removes the run folder only (manifest, logs, and whatever the
  command wrote into it); outputs written elsewhere stay.

### Setting the folder up

The runs root has to be writable by the whole group, and stay so for the
day folders and run folders that users' consoles create in it:

```bash
# once, by whoever administers the shared area (here group "skao")
mkdir -p /SKAO_data/cycle11/almasim-runs
chgrp skao /SKAO_data/cycle11/almasim-runs
chmod 2775 /SKAO_data/cycle11/almasim-runs   # setgid: new folders inherit the group
```

- The **setgid bit** (`2` in `2775`) makes every folder created inside
  belong to the group, whoever creates it.
- Jobs run with **umask 002** (the job wrapper sets it), so what a run writes
  is group-writable too; nothing needs setting in users' shells for that.
- `almasim doctor` checks that the runs root is writable and group-shared
  ("writable, group-shared (setgid)").

A user who wants their runs private sets their own runs root in their user
profile (`~/.config/almasim/almasim.toml`, or the console's Settings page):

```toml
runs_root = "~/almasim-runs"
```

## For administrators: the shared install

One environment serves everyone: the Python every job runs (with almasim,
its web console, its [MCP server](mcp.md), casatools, casatasks, python-casacore
and bokeh (for the Dask dashboard), at the versions
in `uv.lock`), a site profile pointing at it, and a file users source.

```bash
# on a compute node (it downloads Python and packages), from a checkout:
cd frontend && npm ci && npm run build && cd ..
scripts/install_shared.sh /SKAO_data/cycle11/almasim examples/site-profiles/zwicky.toml
```

It makes `python/` (the Python 3.12 the environment runs, uv's own build),
`env/` (the environment), `site.toml` (the template with that environment's
Python filled in), `almasim.sh` and `install.env` (the repo, commit and
template it was built from) under the prefix, all group-writable. The
Python lives under the prefix because uv otherwise keeps it in the
installer's home, which other users usually cannot enter: the environment's
`python` is a link to it, and the script stops if that link points anywhere
else. WSClean and the CASA data are not part of it: the site
profile names the shared ones (`[tools]`). When the template has a
`[tools] noise_models` line (zwicky's does), it also makes `noise-models/`,
setgid and group-writable, and points that line at it: the team's own
[noise models](noise_models.md#the-teams-own-models), which every user's
simulations can name and the console lists. An update leaves that folder
and its models as they are.

**Updating:** from the login node, with the install sourced:

```bash
source /SKAO_data/cycle11/almasim/almasim.sh
almasim update-shared                 # to main; or --ref <branch, tag or commit>
```

It refuses while runs under the site's runs root are not finished (a job
loads almasim from the environment while it runs, so files replaced under it
can break it; `--force` updates anyway). Then it submits one Slurm job that
clones the ref, builds the web app, runs that ref's `install_shared.sh` with
the recorded template, and ends with `almasim doctor`; it waits for the job
and prints the end of its log (`<prefix>/updates/<time>/update.log`). The job
uses the `git`, `npm` and `uv` on your PATH. An install without an
`install.env` needs `--repo` and `--template` once; the update records them.

The environment is reinstalled in place and `site.toml` rewritten from the
template, so change the template (`examples/site-profiles/zwicky.toml`), not
`site.toml`. Running consoles keep the version they started with until their
users restart them (`almasim serve --stop`, then `almasim serve`).

By hand, the same is: from a checkout of the new version, on a compute
node, build the web app and run `install_shared.sh` again as above (or pass
a release's wheel as the third argument).
