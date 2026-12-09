# SparseAutoschedulingBenchmark: Administration Guide

## Competition Runs

Use `competition.config.json` to define the frameworks included in a competition
run. It uses ASV-native `include` entries so every framework can pin a different
set of dependencies:

```bash
pixi run ./bin/run_benchmark.py \
  --config competition.config.json \
  --metrics time peakmem
```

On Slurm, submit a competition with the launcher. It submits two arrays that
share one run directory: `scripts/competition-cpu.slurm` runs the CPU frameworks
on CPU nodes and `scripts/competition-gpu.slurm` runs the GPU frameworks on GPU
nodes (a whole V100 node, `--gres=gpu:V100:2 --exclusive`). A final job combines both arrays' results. Both wrappers
source the shared body in `scripts/competition.sh`, which first runs
`scripts/ensure-pixi-env.sh` so each task's pixi environment matches
`pixi.toml`, installing pixi itself into `~/.pixi/bin` if needed (set
`SAPS_ENSURE_PIXI_ENV` to a replacement script to skip it).

```bash
scripts/submit-competition.sh
# Training set, as smaller arrays:
SAPS_CHUNK_COUNT=8 SAPS_GPU_CHUNK_COUNT=4 scripts/submit-competition.sh --tag suite-train
```

Arguments other than `--resume` and `--after` go to `bin/run_benchmark.py` in
both arrays, so `--tag`, `--no-tag`, `--re`, and `--no-re` override the config's
dataset selection. `SAPS_COMPETITION_ARGS="--metrics time peakmem"` still adds
runner arguments as well.

A framework needs a GPU when its `include` entry in `competition.config.json`
sets `"SAPS_DEVICE": "gpu"` in `env_nobuild`; entries without it run on CPU.
Every `include` entry must also set a unique `SAPS_FRAMEWORK_NAME` in
`env_nobuild`, which names the framework in the combined results. The launcher
refuses a config with a missing or duplicate name, and the combiner rejects
result files without one. A framework can run on both devices by appearing
twice, once with and once without `SAPS_DEVICE`, as PyTorch does with the
names `pytorch` and `pytorch-gpu`.
Each array passes `--device cpu` or `--device gpu` to the runner, which only
builds the matching environments. The launcher skips the GPU array when no
framework needs a GPU. The GPU array runs on V100s (`gpu-v100` on PACE
Phoenix), not A100s, where competition jobs die. V100s are compute capability
7.0, which CUDA 13 no longer targets, so GPU frameworks need CUDA 12 builds:
the GPU wrapper sets `PIP_EXTRA_INDEX_URL` to PyTorch's cu126 index, whose
`torch==2.12.1+cu126` pip prefers over PyPI's CUDA 13 build.

Slurm stdout and stderr logs go to the directory where you submit the job:
`competition-cpu-%A_%a.log`, `competition-gpu-%A_%a.log`,
`competition-combine-%j.log`, `upload-%A_%a.log`, `trace-%A_%a.log`, or
`finalize-metadata-%j.log`. The refresh launcher (`scripts/submit-refresh-jobs.sh`)
also preserves the directory where you invoked it for all three (or four, with
`--with-competition`) jobs' logs. You can submit the Slurm scripts from the
repository root or any subdirectory.

The refresh launcher uploads datasets in one pass on the `cpu-large` partition,
as an eight-task array with 24 CPUs and 720G per task for up to three days.
Each dataset process is capped at 680G, so an oversized dataset fails with
`MemoryError` instead of getting the task killed and skipping the rest of its
chunk. Override the defaults with `SAPS_UPLOAD_CHUNK_COUNT`, `SAPS_UPLOAD_CPUS`,
`SAPS_UPLOAD_MEMORY`, and `SAPS_UPLOAD_MEMORY_LIMIT`. Tracing waits for every
upload task to succeed.

`--cache-datasets` skips the `standard-long` suite, whose datasets take hours
each to prepare. Cache them by selecting the suite explicitly, with a longer
`--process-timeout`:

```bash
pixi run ./bin/run_benchmark.py --cache-datasets --tag suite-standard-long --process-timeout 28800
```

Uploads use the `dataset-upload` AWS profile, which must hold long-lived
access keys with write access to the bucket. Uploads run for days, longer
than any SSO session lasts, so the launcher refuses an SSO profile and
temporary keys with an `aws_session_token`, such as those copied from the AWS
access portal. Create IAM user access keys (IDs starting with `AKIA`). It prompts
for keys if the profile has none, and checks them before submitting. Keep the
keys readable only by you:

```bash
aws configure --profile dataset-upload
chmod 700 ~/.aws
chmod 600 ~/.aws/credentials ~/.aws/config
```

Pass `--with-competition` to `scripts/submit-refresh-jobs.sh` to also submit a
competition run once the upload/trace/merge chain finishes successfully
(`scripts/submit-competition.sh --after <merge job>`), instead of submitting
it separately:

```bash
scripts/submit-refresh-jobs.sh --with-competition
```

The competition scripts email `ahrens@gatech.edu` when the array finishes or
fails. Notifications cover the whole array. Override the recipient at submission
with `sbatch --mail-user=you@example.com scripts/competition-cpu.slurm`, or
edit the `#SBATCH --mail-user` line in both wrappers.

Normal timing runs exit successfully after saving results even when individual
benchmarks fail or time out; their failures remain in the saved diagnostics and
the printed failure count. Harness errors such as environment installation or
result-writing failures still produce a nonzero exit status. Correctness-check,
dataset-caching, and tracing modes retain their stricter exit behavior.

The competition config selects the standard datasets and uses one timing round
per benchmark, with ASV's normal repeated measurements. The launcher submits a
128-task CPU array and a 32-task GPU array, so it holds fewer GPU nodes, with a
twelve-hour time limit per task (set `SAPS_CHUNK_COUNT` and
`SAPS_GPU_CHUNK_COUNT` to change the sizes). Each task runs a deterministic set of the
selected datasets. All competition outputs live in the run directory, named
after the CPU array's job ID. GPU tasks write to `task_gpu_<index>/`:

```text
competition/run_<cpu-array-job-id>/
  task_0/
    results/       # ASV measurements and saved diagnostics
    machine_files/
    outputs/       # task-specific reports
  task_1/
  ...
  task_gpu_0/
  ...
  results.json     # combined measurements from all tasks and frameworks
  machines.json   # machine descriptions, indexed by ID
```

Slurm benchmark environments and pip/virtualenv caches live under
`$TMPDIR/saps-competition-<job-id>-<task-index>/` on the assigned node. The wrapper
requests 50 GB of local temporary disk per node with `--tmp=50G`. These files are
removed by Slurm when the job ends and rebuilt when resuming; saved results stay
in the run directory. This avoids filling the shared scratch file-count quota
with separate Python installations for every task. The existing pixi
environment is still used to launch the runner.

Older runs may still have `task_*/env` directories on shared storage. Delete those
environment directories only after their jobs have stopped; retain the result
directories for resume. Updating the wrapper affects newly submitted jobs.

Dataset inputs use the repository's shared `.saps/outputs/cache`, across runs,
tasks, frameworks, uploads, and statistics tracing. Nodes using the same shared
checkout reuse the same cache. Set `SAPS_CACHE_DIR` before launching the runner
to use a different shared directory; it is independent of `--saps-dir` and chunk
selection. Cache files are named by content hash, and downloads are verified
before being published atomically. Concurrent requests for the same cache file
wait on a file lock and reuse the first completed download; different datasets
can download in parallel.

Benchmark runs use the manifest's recorded digest without comparing source paths
or freshness hashes against the benchmark environment. Freshness is checked by
the dataset refresh/upload workflow. Downloaded files still have their checksums
verified before entering the shared cache. Missing manifest entries or unavailable
prepared data fail setup with an instruction to run `--cache-datasets`; normal
runs never regenerate cacheable inputs or write manifest metadata.

Prune unused manifest entries using `metadata.json` as the source of truth:

```bash
pixi run ./bin/prune_manifest.py --dry-run
pixi run ./bin/prune_manifest.py
```

The script removes entries absent from metadata or belonging only to generators
with `cacheable: false`, preserving retained records regardless of freshness.
Regenerate metadata first if benchmark definitions have changed. Use `--metadata`
and `--manifest` for alternate files; the manifest also honors `SAPS_MANIFEST_PATH`.
Pruning does not delete local cache files or remote objects.

When a source change leaves generated data unchanged, or a source can no longer
be downloaded, mark the existing uploads as current instead of regenerating them.
Select datasets with `--tag`, `--no-tag`, `--re`, and `--no-re`, as for
`run_benchmark.py`:

```bash
pixi run ./bin/generate_metadata.py
pixi run ./bin/mark_fresh.py --re '^suitesparse_matrix$' --dry-run
pixi run ./bin/mark_fresh.py --re '^suitesparse_matrix$'
```

Only entries that already have an uploaded digest for the same source file are
marked. Entries that were never cached are listed and left for `--cache-datasets`.

The same selection also restamps trace records in `statistics.json` (or
`--statistics`), including those for uncached generators, so their statistics
tags survive the source change. Fold them back into metadata afterwards:

```bash
pixi run ./bin/generate_metadata.py --statistics statistics.json
```

Generators marked `cacheable = False` still assemble benchmark inputs during
setup from their shared source datasets. Those transformations must preserve
sparsity and use prepared data. The G-CARE downloader reads graph matrices,
queries, and ground-truth counts. The shell generator wraps its returned arrays
and metadata in a `DataInstance` for the storage backend to cache. The regular
subgraph generator assembles each query from that cached input without calling
the downloader or reading source files.
Older G-CARE caches need a one-time refresh from the repository root:

```bash
pixi run ./bin/run_benchmark.py --cache-datasets --re '^gcare_graph$'
```

Run this in the dataset-upload environment with its configured storage backend.
The shell places G-CARE source files under the storage backend's cache directory
in `gcare/`.

SuiteSparse source downloads used during cache preparation also share this cache,
under `suitesparse/<group>/<name>`. A lock and atomic publication let workers reuse
one completed source download across its RHS selections. The `suitesparse_matrix_shell`
cache stores each matrix with all compatible RHS vectors once. Uncached solver
generators select individual RHS columns after fetching that shared entry.
Older caches that stored one entry per RHS need a one-time refresh in the
dataset-upload environment:

```bash
pixi run ./bin/generate_metadata.py
pixi run ./bin/run_benchmark.py --cache-datasets --re '^suitesparse_matrix_shell$'
```

SNAP graphs are prepared by `suitesparse_matrix_shell` and stored once under
`suitesparse_matrix/SNAP/<name>/<digest>.bsp.h5`. BFS, Bellman-Ford, centrality, connected
components, FastSV, PageRank, transitive closure/reduction, triangle counting, and four-clique
counting reuse those graphs. The uncached `snap_graph` generator reads these
prepared SuiteSparse inputs and returns only the matrix, preserving its values
and dimensions. Bellman-Ford derives its sparse distance representation
during setup. Source archives share the `suitesparse/SNAP/` cache.

The GAP and SNAP algorithm generators compute references during setup and
store them in `DataInstance.ref_outputs` and `ref_meta`. Checks only compare those
stored results; reference computation is outside the timed benchmark and the
existing dataset serialization preserves it for future caching. Consumer
generators remain uncached for now, so setup recomputes these references.

igraph supplies BFS/shortest-path distances, weak connected components (also
used to check FastSV), betweenness centrality, and PageRank. The calls live in
the generators. BC uses the same four sources per GAP/SNAP trial, including
repeats, source dependencies, and maximum-score normalization. PageRank reverses
the edges to match the benchmark's column-source convention; checks allow the
L1 error bound from its stopping tolerance or finite iteration budget. FastSV
inputs are symmetrized and stripped of self-loops to compute weak components.
MCL and weighted two-hop transitive reduction retain their SciPy references;
these computations do not have equivalent igraph routines.
Unit-edge GAP/SNAP inputs use boolean storage wherever the kernel supports it,
including BC, PageRank, and MCL; numeric work arrays are created as needed.

Bounded transitive closure and Floyd–Warshall references respect the generator's
`max_squarings` hop limit and generate the complete result for every graph.
Closure uses boolean sparse matrices; unit-weight shortest paths also use
boolean frontiers, recording the first hop that reaches each pair. Weighted
shortest paths retain numeric distances. Generation and checking preserve
sparse storage and compare every entry. BFS checks hop-distance levels, which
are deterministic even when different parent trees are valid. Single- and
multi-source searches check all requested sources. Existing hand-checked fixtures, exact
clique counts, and subgraph-matching ground truth remain in use.

Triangle and four-clique reference counts use simple undirected graphs: ignore
edge weights and directions, merge duplicate edges, remove self-loops, and store
only the strict upper triangle. Each clique is counted once. Prefer the published
[GraphMiner triangle table](https://github.com/chenxuhao/GraphMiner/blob/2a76e3f612e40e46a821d603ca11d10fcbc63ddd/src/triangle/README.md)
and [clique table](https://github.com/chenxuhao/GraphMiner/blob/2a76e3f612e40e46a821d603ca11d10fcbc63ddd/src/clique/README.md)
where the input graphs match:

| SAPS dataset | GraphMiner row | Reference counts |
| --- | --- | --- |
| `soc-LiveJournal1` | `livej` | Triangles and four-cliques |
| `com-Orkut` | `com-Orkut` | Triangles and four-cliques |
| `cit-Patents` | `cit-Patents` | Triangles and four-cliques |
| `com-Friendster` | `friendster` | Triangles and four-cliques |
| `twitter7` | `twitter40` | Triangles and four-cliques |
| `GAP-twitter` | `twitter40` | Triangles |

[SuiteSparse documents the equivalence of GAP-twitter and twitter7](https://sparse.tamu.edu/GAP/GAP-twitter)
after removing self-loops and weights and disregarding isolated vertices.
GraphMiner's `youtube`, `patent_citations`, and `uk2007` are different graphs from
`com-Youtube`, `cit-Patents`, and `GAP-web`; their counts cannot be substituted.
Likewise, `livej` matches `soc-LiveJournal1`, not `com-LiveJournal`.
For the other datasets, triangle references come from the SNAP dataset pages,
[LAGraph's GAP counts](https://github.com/GraphBLAS/LAGraph/blob/7543de1f310371c540c23ff5da82705aa4e94ea0/src/benchmark/tc_demo.c#L22-L27),
or local computation as marked in `triangle_counting.py`. The remaining
four-clique references are locally computed with `scripts/compute_graph_counts.py`
using the benchmark generators. They are not published GraphMiner totals.

Each dataset descriptor carries its integer `expected` count. Generators use
`int64` adjacency values and reference scalars; correctness checks require an
integer scalar exactly equal to the reference, with no floating-point tolerance.

Regenerate metadata and prepare the SuiteSparse cache before running these consumers
with the SuiteSparse sources:

```bash
pixi run ./bin/generate_metadata.py
pixi run ./bin/run_benchmark.py --cache-datasets --re '^suitesparse_matrix_shell$'
```

The 68 SuiteSparse SNAP sources are explicitly listed in
`src/saps/benchmarks/snap.py` and the shared inventory in
`src/saps/benchmarks/suitesparse.py`. Add new sources to both inventories, then
regenerate metadata and prepare the SuiteSparse cache. Entries without SuiteSparse
matrices remain commented out with their original metadata and are not exposed
by SNAP generators.

The OpenML shell caches the feature matrix together with train/test row indices
from a pinned task, repeat, fold, and sample. MNIST uses task 3573 and Fashion-MNIST uses
task 146825, both at repeat 0, fold 0, sample 0. ANN generators consume these splits;
clustering generators can still consume the complete feature matrix. Refresh old
OpenML caches that contain only the feature matrix with:

```bash
pixi run ./bin/run_benchmark.py --cache-datasets --re '^openml_dataset$'
```

All source downloaders honor `SAPS_CACHE_DIR` (default `.saps/outputs/cache`)
and lock the cache check, download, and extraction so concurrent jobs reuse
completed files. Source subdirectories are `suitesparse`, `frostt`,
`gcare`, `nemo`, `ewap`, `slicot`, `mccomp`, `qasmbench`, `ogb`, and `kaggle`; LTH model files
use `artifacts/lth`. An explicit downloader `data_dir` takes precedence.
These source caches persist independently of job-local environments and `$TMPDIR`.
G-CARE records completed extraction so later loads reuse the extracted files.
So do the Model Counting Competition 2020-2024 archives under `mccomp/zenodo`.
`--cache-datasets` downloads the eight that the listed instances come from,
about 2 GB, or 4 GB on disk once unpacked; `scripts/scan_mccomp_pool.py`, which
lists the instances, reads all 20.


Each finishing task refreshes the combined files with the results saved so far.
To rebuild the highest-numbered Slurm run, run from the repository root:

```bash
pixi run ./scripts/combine_competition_results.py
```

The script also works from `scripts/` as `pixi run ./combine_competition_results.py`.
To select an earlier run explicitly:

```bash
pixi run ./scripts/combine_competition_results.py \
  --run-directory competition/run_12345
```

The combined JSON follows `metadata.json`'s
`benchmarks → generators → datasets → results` hierarchy. Dataset names are
matched using metadata's `asv_ids` and `asv_param` values, rather than parameter
positions. Each result contains a metric, value, status, statistics, samples,
and references to its framework, machine, source file, and diagnostics.
Framework definitions, source information (including commit and environment),
and diagnostics appear once in top-level tables. Machine references resolve
through `machines.json`. Source file paths are relative to `run_directory`.
Use `--metadata PATH` to combine against a different metadata file.

Run directories are not committed. Once a run finishes, upload its combined
files to S3, which records their public URLs in `history.json`, and commit
`history.json`:

```bash
AWS_PROFILE=dataset-upload pixi run ./bin/upload_results.py
```

The script uploads the highest-numbered run unless given `--run-directory`,
writing `results.json` and `machines.json` to
`s3://sparse-array-programming-suite/competition/run_<job-id>/`. It needs
credentials with write access to the bucket. Uploading a run again replaces its
entry in `history.json`.

Diagnostics retain ASV's `errcode`, `stderr`, parameter names, start time, and
duration. ASV reports these per benchmark invocation, potentially covering
multiple datasets; those results share a diagnostic reference. Resume preserves
the diagnostics and machine attribution for retained measurements. Older ASV
files can still be combined, but their missing diagnostics cannot be recovered;
the machine listing uses whatever machine identity those files recorded.
Unselected parameters are omitted. Recorded skips have `status: "skipped"`;
nonfinite results have `status: "failed"` with `reason: "nonfinite"`.
Non-finite values become JSON `null` rather than nonstandard `NaN` literals.

The runner saves each dataset's status in `saps.runs[].parameter_statuses`;
the combined results expose the status and phase directly:

- `ok`: a finite result with no reported failure.
- `skipped`: the framework or benchmark skipped this dataset.
- `failed`: an exception, failed correctness check, or nonfinite result.
- `measurement_timeout`: warmup and measurements exceeded `measurement_timeout`,
  or the ASV process timed out during the measurement phase.
- `setup_timeout`: the ASV process timed out before measurements started.
- `teardown_timeout`: the ASV process timed out during checks, cleanup, or result
  finalization.

`measurement_timeout` covers warmup and measurements together, not each call.
Timing starts at the end of setup and stops at the beginning of teardown. ASV
can repeat setup/teardown between samples, so elapsed measurement time accumulates
across those intervals within each worker. Setup and correctness checks do not
count against it. There is no extra clock read or timeout wrapper around `run`.
Normal ASV timing includes warmup and at least one subsequent measured call;
`--quick` and peak-memory runs retain ASV's single-call behavior.

When teardown detects an overrun, it skips correctness checks, cleans up, and
raises `MeasurementTimeout`, preserving the `measurement_timeout` result status.
A call that never returns is stopped by ASV's `process_timeout`. Timeout records
include `timeout_source` (`measurement` or `process`); measurement overruns also
record `elapsed_seconds` and `timeout_seconds`.

Both limits can be set independently in the CLI or config. Defaults are 60 seconds
for measurement and 180 seconds per worker (5000 for dataset caching); checks do
not automatically double the process allowance. Measurement limits are disabled
for caching and statistics tracing. To give setup or checks more time, increase
`--process-timeout` while keeping `--measurement-timeout` unchanged.

Direct runs using `competition.config.json` write beneath
`competition/run_local/task_0/`; combine those with
`--run-directory competition/run_local`.

Competition runs filter out dataset/metric entries that already have saved
results for each environment. To continue a Slurm run, submit the same array shape
and configuration with its existing run directory:

```bash
SAPS_CHUNK_COUNT=128 SAPS_GPU_CHUNK_COUNT=32 scripts/submit-competition.sh --resume competition/run_12345
# Or rerun part of one array; SAPS_CHUNK_COUNT keeps the original chunking:
SAPS_CHUNK_COUNT=128 sbatch --array=19-23 scripts/competition-cpu.slurm \
  --resume competition/run_12345
# SAPS_GPU_CHUNK_COUNT does the same for the GPU array:
SAPS_GPU_CHUNK_COUNT=32 sbatch --array=3 scripts/competition-gpu.slurm \
  --resume competition/run_12345
```

Only missing or null results run again. Results are saved after each environment;
work interrupted before it was saved runs again. New jobs use their own
submission-directory logs while continuing results in the original run directory.
For direct runner use, pass `--resume` with the same `--results-dir` and `--machine`.
The competition config enables this automatically. Results from another commit,
environment, or benchmark version are not reused.


## Freshness

SAPS records freshness so generated artifacts can be checked against the code that produced them. Freshness includes:

- The source file containing the benchmark, generator, or dataset class.
- The hash of local source files imported by that class.
- External dependency module names.
- External dependency names and installed dependency versions in the freshness hash.

Freshness is checked for:

- `metadata.json`: benchmark, generator, and dataset metadata.
- `statistics.json`: trace-derived tags for datasets selected by the `suite-trace` tag.
- `manifest.json`: cached dataset digests and freshness records.
- Remote storage: every manifest record must point to an object that exists in the configured backend.

After changing benchmark code, generator code, metadata, dependency imports, or storage behavior, regenerate the affected artifacts:

```bash
pixi run ./bin/generate_metadata.py
pixi run ./bin/run_benchmark.py --trace-statistics --tag suite-trace --process-timeout 30 --show-stderr
pixi run ./bin/generate_metadata.py --statistics statistics.json
pixi run ./bin/run_benchmark.py --cache-datasets
```

Do not edit freshness hashes by hand.

## Refresh Workflow And Dataset Uploads

The repository has a manually dispatched GitHub Actions workflow named `refresh`
that can regenerate the large derived artifacts in CI. We typically use it
before publishing a version, to stay in sync with changes to benchmark metadata,
trace behavior, generator output, dependency-sensitive freshness, or
storage behavior enough that local regeneration is inconvenient or likely to
differ from CI.

The refresh workflow does three things:

- Builds `metadata.json` once for filtering and again after tracing to fold in fresh statistics tags.
- Runs trace statistics in four chunks, then merges the chunks into `statistics.json`.
- Runs dataset caching/upload in four chunks, then merges the chunks into `manifest.json`.

The data jobs use the configured S3 backend and bucket from `.github/workflows/refresh.yml`. Public dataset reads do not need credentials, but uploads do need the repository AWS secrets. The workflow uploads generated JSON as GitHub Actions artifacts:

- `saps-metadata`: generated `metadata.json`.
- `saps-metadata-final`: generated `metadata.json` with fresh statistics tags folded in.
- `saps-statistics-final`: merged `statistics.json`.
- `saps-manifest-final`: merged `manifest.json`.

After the workflow finishes, download the final artifacts, replace the corresponding files in the PR, and run the freshness tests locally:

```bash
pixi install
pixi run pytest -m freshness tests/test_freshness.py
```

Do not commit `.saps/outputs/cache`, `.saps/outputs/results`, or trace scratch output. Only commit the source changes and the refreshed JSON files.

Run the uploader.

```bash
REMOTE_STORAGE_BACKEND=s3 \
REMOTE_STORAGE_BUCKET=sparse-array-programming-suite \
AWS_ACCESS_KEY_ID=... \
AWS_SECRET_ACCESS_KEY=... \
AWS_DEFAULT_REGION=us-east-1 \
  pixi run ./bin/run_benchmark.py --cache-datasets
```

Dataset digests should be content hashes of serialized data. Freshness records belong in manifest metadata; they should not force a new remote object when the data bytes have not changed.