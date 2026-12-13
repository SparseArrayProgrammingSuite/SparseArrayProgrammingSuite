# SparseAutoschedulingBenchmark: Administrator Guide

## Competition Runs

1. **Config**: Use `competition.config.json` to define the frameworks included in a competition run. It uses ASV-native `include` entries so every framework can pin a different set of dependencies. 
  - A framework needs a GPU when its `include` entry in `competition.config.json` sets `"SAPS_DEVICE": "gpu"` in `env_nobuild`; entries without it run on CPU.
  - A framework can run on both devices by appearing twice, once with and once without `SAPS_DEVICE`, as PyTorch does with the names `pytorch` and `pytorch-gpu`.

2. **Execution**: The competition config selects the standard datasets and uses one timing round per benchmark, with ASV's normal repeated measurements. The launcher submits a 128-task CPU array and a 32-task GPU array, so it holds fewer GPU nodes, with a twelve-hour time limit per task (set `SAPS_CHUNK_COUNT` and `SAPS_GPU_CHUNK_COUNT` to change the sizes). Each task runs a deterministic set of the selected datasets. 
  
  - On Slurm, submit a competition with the launcher.

    ```bash
    scripts/submit-competition.sh
    # Training set, as smaller arrays:
    SAPS_CHUNK_COUNT=8 SAPS_GPU_CHUNK_COUNT=4 scripts/submit-competition.sh --tag suite-train
    ```

  - It submits two arrays that share one run directory, a final job combines both arrays' results.
    - `scripts/competition-cpu.slurm` runs the CPU frameworks on CPU nodes 
    - `scripts/competition-gpu.slurm` runs the GPU frameworks on GPU nodes (a whole V100 node, `--gres=gpu:V100:2 --exclusive`). 
  - Slurm stdout and stderr logs go to the directory where you submit the job: `competition-cpu-%A_%a.log`, `competition-gpu-%A_%a.log`, `competition-combine-%j.log`, `upload-%A_%a.log`, `trace-%A_%a.log`, or `finalize-metadata-%j.log`. 

  - The competition scripts email `ahrens@gatech.edu` when the array finishes or fails. Notifications cover the whole array. Override the recipient at submission with `sbatch --mail-user=you@example.com scripts/competition-cpu.slurm`, or edit the `#SBATCH --mail-user` line in both wrappers.

  - Normal timing runs exit successfully after saving results even when individual benchmarks fail or time out; their failures remain in the saved diagnostics and the printed failure count. Harness errors such as environment installation or result-writing failures still produce a nonzero exit status. Correctness-check, dataset-caching, and tracing modes retain their stricter exit behavior.

  - Slurm benchmark environments and pip/virtualenv caches live under `$TMPDIR/saps-competition-<job-id>-<task-index>/` on the assigned node. The wrapper requests 50 GB of local temporary disk per node with `--tmp=50G`. These files are removed by Slurm when the job ends and rebuilt when resuming; saved results stay in the run directory. This avoids filling the shared scratch file-count quota with separate Python installations for every task. Older runs may still have `task_*/env` directories on shared storage. Delete those environment directories only after their jobs have stopped; retain the result directories for resume. 

  - Dataset inputs use the repository's shared `.saps/outputs/cache`, across runs, tasks, frameworks, uploads, and statistics tracing. Nodes using the same shared checkout reuse the same cache. Set `SAPS_CACHE_DIR` before launching the runner to use a different shared directory; it is independent of `--saps-dir` and chunk selection. Cache files are named by content hash, and downloads are verified before being published atomically. Concurrent requests for the same cache file wait on a file lock and reuse the first completed download; different datasets can download in parallel.

3. **Results**: 
  - Each finishing task refreshes the combined files with the results saved so far. To rebuild the highest-numbered Slurm run, run from the repository root:

    ```bash
    pixi run ./scripts/combine_competition_results.py
    ```

  - Once a run finishes, upload its combined files to S3, which records their public URLs in `history.json`, and commit `history.json`. The script uploads the highest-numbered run unless given `--run-directory`,
writing `results.json` and `machines.json` to `s3://sparse-array-programming-suite/competition/run_<job-id>/`. It needs credentials with write access to the bucket. Uploading a run again replaces its entry in `history.json`.

    ```bash
    AWS_PROFILE=dataset-upload pixi run ./bin/upload_results.py
    ```


4. **Diagnostics**: ASV reports `errcode`, `stderr`, parameter names, start time, and duration per benchmark invocation The runner saves each dataset's status in `saps.runs[].parameter_statuses`; the combined results expose the status and phase directly:

- `ok`: a finite result with no reported failure.
- `skipped`: the framework or benchmark skipped this dataset.
- `failed`: an exception, failed correctness check, or nonfinite result.
- `measurement_timeout`: warmup and measurements exceeded `measurement_timeout`,
  or the ASV process timed out during the measurement phase.
- `setup_timeout`: the ASV process timed out before measurements started.
- `teardown_timeout`: the ASV process timed out during checks, cleanup, or result
  finalization.


5. **Resume a run**: To continue a Slurm run, submit the same array shape and configuration with its existing run directory. Competition runs filter out dataset/metric entries that already have saved results for each environment. Only missing or null results run again. Results are saved after each environment; work interrupted before it was saved runs again. New jobs use their own submission-directory logs while continuing results in the original run directory.

  ```bash
  SAPS_CHUNK_COUNT=128 SAPS_GPU_CHUNK_COUNT=32 scripts/submit-competition.sh --resume competition/run_12345
  # Or rerun part of one array; SAPS_CHUNK_COUNT keeps the original chunking:
  SAPS_CHUNK_COUNT=128 sbatch --array=19-23 scripts/competition-cpu.slurm \
    --resume competition/run_12345
  # SAPS_GPU_CHUNK_COUNT does the same for the GPU array:
  SAPS_GPU_CHUNK_COUNT=32 sbatch --array=3 scripts/competition-gpu.slurm \
    --resume competition/run_12345
  ```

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

## Dataset Upload



## Refresh Workflow And Dataset Uploads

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


## dataset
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

Regenerate metadata and prepare the SuiteSparse cache before running these consumers
with the SuiteSparse sources:

```bash
pixi run ./bin/generate_metadata.py
pixi run ./bin/run_benchmark.py --cache-datasets --re '^suitesparse_matrix_shell$'
```




