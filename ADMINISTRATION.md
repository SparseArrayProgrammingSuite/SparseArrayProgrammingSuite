# SparseAutoschedulingBenchmark: Administrator Guide

This guide covers maintaining the suite's data and running competitions. It uses three terms:

- **Freshness**: a hash that records which code produced a generated file. Data whose freshness no longer matches the code is stale.
- **Dataset upload**: generating datasets and storing them in S3, recorded in `manifest.json`. Only stale or missing datasets are rebuilt.
- **Refresh**: the full pipeline. It regenerates metadata, uploads datasets, traces statistics, and merges the results back into metadata.

## Freshness

Every benchmark, generator, and dataset has a freshness hash, computed from:

- the source file that defines its class,
- the local source files that file imports,
- the names and installed versions of its external dependencies.

The hash is recorded in, and checked against:

| File | Contents |
| --- | --- |
| `metadata.json` | Benchmark, generator, and dataset metadata. |
| `statistics.json` | Trace-derived tags for datasets in the `suite-trace` suite. |
| `manifest.json` | Digests of uploaded datasets. Every record must point to an object that exists in remote storage. |

Changing benchmark code, generator code, imports, or dependency versions makes the affected records stale. Fix them with a [refresh](#refresh), or with [`mark_fresh.py`](#marking-existing-data-fresh) if the change does not affect the output. Never edit freshness hashes by hand.

Benchmark runs do not check freshness. They download whatever digest the manifest records and verify its checksum. A missing manifest entry fails setup and tells you to run `--cache-datasets`. Normal runs never regenerate data or write to the manifest.

## Dataset Upload

`run_benchmark.py --cache-datasets` generates each dataset, uploads it, and records it in `manifest.json`. It skips datasets whose manifest entry already matches the current file and freshness. Only datasets in the `standard`, `standard-long`, `shell`, or `test` suites are uploaded.

Digests are content hashes of the serialized data. Freshness lives only in the manifest, so a new freshness hash on unchanged data does not create a new remote object.

### AWS credentials

Uploads use the `dataset-upload` AWS profile, which needs write access to the `sparse-array-programming-suite` bucket. Uploads run for days, longer than any SSO session. Use long-lived IAM user access keys (IDs start with `AKIA`), not SSO or temporary keys with an `aws_session_token`. The refresh launcher refuses both kinds.

```bash
aws configure --profile dataset-upload
chmod 700 ~/.aws
chmod 600 ~/.aws/credentials ~/.aws/config
```

### Running an upload

Uploads normally run as part of a [refresh](#refresh). To run one by hand, for example on a single dataset:

```bash
AWS_PROFILE=dataset-upload \
REMOTE_STORAGE_BACKEND=s3 \
REMOTE_STORAGE_BUCKET=sparse-array-programming-suite \
  pixi run ./bin/run_benchmark.py --cache-datasets --re '^gcare_graph$'
```

`--cache-datasets` skips the `standard-long` suite by default, because each of its datasets takes hours to prepare. Select it explicitly and give it a longer timeout:

```bash
pixi run ./bin/run_benchmark.py --cache-datasets --tag suite-standard-long --process-timeout 28800
```

### Marking existing data fresh

When a source change leaves the generated data unchanged, or a source can no longer be downloaded, re-stamp the existing records instead of regenerating them. Select datasets with `--tag`, `--no-tag`, `--re`, and `--no-re`, as with `run_benchmark.py`:

```bash
pixi run ./bin/generate_metadata.py
pixi run ./bin/mark_fresh.py --re '^suitesparse_matrix$' --dry-run
pixi run ./bin/mark_fresh.py --re '^suitesparse_matrix$'
pixi run ./bin/generate_metadata.py --statistics statistics.json
```

- Only manifest entries already uploaded for the same source file are marked. Datasets that were never cached are listed and left for `--cache-datasets`.
- Trace records in `statistics.json` are re-stamped too, including those of uncached generators. The last command folds their statistics tags back into metadata.

### Pruning the manifest

Remove manifest entries that are no longer in `metadata.json`, or that belong only to generators with `cacheable: false`. Regenerate metadata first if benchmark definitions changed.

```bash
pixi run ./bin/prune_manifest.py --dry-run
pixi run ./bin/prune_manifest.py
```

Use `--metadata` and `--manifest` (or `SAPS_MANIFEST_PATH`) to point at other files. Pruning does not delete local cache files or remote objects.

### One-time cache migrations

Caches written by older versions need to be rebuilt once, from the repository root, with the upload credentials above.

- **G-CARE**: the shell generator now caches graphs, queries, and ground-truth counts together under `gcare/` in the cache directory.

  ```bash
  pixi run ./bin/run_benchmark.py --cache-datasets --re '^gcare_graph$'
  ```

- **SuiteSparse**: `suitesparse_matrix_shell` now stores each matrix once with all of its compatible RHS vectors, instead of one entry per RHS.

  ```bash
  pixi run ./bin/generate_metadata.py
  pixi run ./bin/run_benchmark.py --cache-datasets --re '^suitesparse_matrix_shell$'
  ```

## Refresh

A refresh brings `metadata.json`, `manifest.json`, and `statistics.json` back in line with the code. Run one after changing benchmarks, generators, dependencies, or storage behavior, and before publishing a version. It runs these steps:

1. Generate `metadata.json` with current freshness hashes.
2. Upload stale or missing datasets, in chunks.
3. Trace statistics in chunks. This starts only after every upload chunk succeeds.
4. Merge the statistics chunks and regenerate `metadata.json` with the new statistics tags.

The same steps without chunking, run locally:

```bash
pixi run ./bin/generate_metadata.py
pixi run ./bin/run_benchmark.py --cache-datasets
pixi run ./bin/run_benchmark.py --trace-statistics --tag suite-trace --process-timeout 30 --show-stderr
pixi run ./bin/generate_metadata.py --statistics statistics.json
```

### On Slurm

```bash
scripts/submit-refresh-jobs.sh
# Also start a competition once the refresh succeeds:
scripts/submit-refresh-jobs.sh --with-competition
```

The upload stage is an eight-task array on `cpu-large`, with 24 CPUs and 720G per task, for up to three days. Each dataset process is capped at 680G. An oversized dataset then fails with `MemoryError`, instead of the task being killed and the rest of its chunk skipped.

| Variable | Default |
| --- | --- |
| `SAPS_UPLOAD_CHUNK_COUNT` | `8` |
| `SAPS_UPLOAD_CPUS` | `24` |
| `SAPS_UPLOAD_MEMORY` | `720G` |
| `SAPS_UPLOAD_MEMORY_LIMIT` | `680G` |
| `SAPS_TRACE_CHUNK_COUNT` | `8` |

Logs go to the submission directory: `upload-%A_%a.log`, `trace-%A_%a.log`, and `finalize-metadata-%j.log`.

### On GitHub Actions

The `refresh` workflow (`.github/workflows/refresh.yml`) is dispatched manually. It runs the same steps with four upload chunks and four trace chunks, using the repository's AWS secrets. It publishes these artifacts:

| Artifact | Contents |
| --- | --- |
| `saps-metadata-final` | `metadata.json` with statistics tags folded in. |
| `saps-statistics-final` | Merged `statistics.json`. |
| `saps-manifest-final` | Merged `manifest.json`. |

### Committing the results

Copy the refreshed JSON files into your branch, then run the freshness tests:

```bash
pixi install
pixi run pytest -m freshness tests/test_freshness.py
```

Commit only source changes and the refreshed JSON files. Do not commit `.saps/outputs/cache`, `.saps/outputs/results`, or trace scratch output.

## Competition Runs

### Configuring frameworks

`competition.config.json` lists the frameworks in a competition. It uses ASV `include` entries, so each framework can pin its own dependencies.

- A framework runs on GPU when its entry sets `"SAPS_DEVICE": "gpu"` in `env_nobuild`. Otherwise it runs on CPU.
- To run a framework on both devices, list it twice, with and without `SAPS_DEVICE`. PyTorch does this as `pytorch` and `pytorch-gpu`.

The config selects the standard datasets, with one timing round per benchmark and ASV's usual repeated measurements.

### Submitting

```bash
scripts/submit-competition.sh
# Training set, with smaller arrays:
SAPS_CHUNK_COUNT=8 SAPS_GPU_CHUNK_COUNT=4 scripts/submit-competition.sh --tag suite-train
```

The launcher submits two arrays that share a run directory, then a job that combines their results. Each task runs a fixed subset of the datasets, with a twelve-hour limit.

| Script | Runs | Default size |
| --- | --- | --- |
| `scripts/competition-cpu.slurm` | CPU frameworks on CPU nodes | 128 tasks (`SAPS_CHUNK_COUNT`) |
| `scripts/competition-gpu.slurm` | GPU frameworks on a whole V100 node (`--gres=gpu:V100:2 --exclusive`) | 32 tasks (`SAPS_GPU_CHUNK_COUNT`) |

Logs go to the submission directory: `competition-cpu-%A_%a.log`, `competition-gpu-%A_%a.log`, and `competition-combine-%j.log`. Both scripts email `ahrens@gatech.edu` when an array finishes or fails. Change the recipient with `sbatch --mail-user=...` or the `#SBATCH --mail-user` line in each script.

A timing run exits successfully even when individual benchmarks fail or time out; their failures are in the results. Harness errors, such as a failed environment install, still exit nonzero.

### Storage

- **Environments**: each task builds its benchmark environments under `$TMPDIR/saps-competition-<job-id>-<task-index>/` on its node (`--tmp=50G`). Slurm deletes them when the job ends. This keeps per-task Python installs off the shared scratch file quota. Older runs may have left `task_*/env` directories on shared storage. Delete them once their jobs have stopped, but keep the result directories so the runs can be resumed.
- **Datasets**: all runs, tasks, uploads, and traces share the repository's `.saps/outputs/cache`. Set `SAPS_CACHE_DIR` to use another shared directory. Downloads are verified and locked, so concurrent tasks reuse a single download.

### Results

Each finished task updates the combined results. To rebuild them for the highest-numbered run:

```bash
pixi run ./scripts/combine_competition_results.py
```

When a run is complete, upload its `results.json` and `machines.json` to `s3://sparse-array-programming-suite/competition/run_<job-id>/`, then commit the updated `history.json`. The script uploads the highest-numbered run unless given `--run-directory`. Uploading a run again replaces its entry in `history.json`.

```bash
AWS_PROFILE=dataset-upload pixi run ./bin/upload_results.py
```

Each dataset's status is saved in `saps.runs[].parameter_statuses` and appears in the combined results:

| Status | Meaning |
| --- | --- |
| `ok` | A finite result with no reported failure. |
| `skipped` | The framework or benchmark skipped this dataset. |
| `failed` | An exception, a failed correctness check, or a nonfinite result. |
| `setup_timeout` | Timed out before measurements started. |
| `measurement_timeout` | Warmup and measurements took longer than `measurement_timeout`, or the process timed out while measuring. |
| `teardown_timeout` | Timed out during checks, cleanup, or result finalization. |

### Resuming

Resubmit with the same array sizes and the existing run directory. Only datasets with missing or null results run again. Results are saved after each environment finishes, so work that was interrupted before saving is redone. New logs go to the new submission directory, while results continue in the original run directory.

```bash
SAPS_CHUNK_COUNT=128 SAPS_GPU_CHUNK_COUNT=32 scripts/submit-competition.sh --resume competition/run_12345
# Rerun some tasks of one array, keeping the original chunking:
SAPS_CHUNK_COUNT=128 sbatch --array=19-23 scripts/competition-cpu.slurm --resume competition/run_12345
SAPS_GPU_CHUNK_COUNT=32 sbatch --array=3 scripts/competition-gpu.slurm --resume competition/run_12345
```
