# SparseApplicationBenchmark

Sparse array programming frameworks, such as [SciPy](https://scipy.org) or [pydata/sparse](https://sparse.pydata.org/en/stable/), are getting more advanced. Because sparse performance depends heavily on input sparsity patterns and full application structure, we need realistic applications to make informed design decisions. This benchmark suite consists of applications written with collective operations, such as `+`, `*`, `sum`, and `reduce`, over sparse arrays.

The programs are adapted from real-world applications using a straightforward translation to an [array-programming](https://en.wikipedia.org/wiki/Array_programming#Array_languages) style. The standard benchmark function is plain Python using [Array API](https://data-apis.org/array-api/latest/API_specification/) functions, minimal control flow, and no framework-specific shortcuts.

We take inspiration from benchmark suites in the database community, such as [pandasbench](https://arxiv.org/abs/2506.02345), [Join Order Benchmark](https://dl.acm.org/doi/10.14778/2850583.2850594), and [TPC-H](https://www.tpc.org/tpch/).

## Installation

SparseApplicationBenchmark uses [pixi](https://pixi.sh) for its environments. To install the project with its data generation and test/development dependencies:

```bash
pixi install
```

`pixi.toml` defines the environments:

- **default**: the `generate` and `test` features. `generate` pins every package, including indirect dependencies, to an exact version. Dataset freshness hashes include installed dependency versions, so `bin/generate_metadata.py`, `bin/run_benchmark.py --cache-datasets`, and `--trace-statistics` refuse to run unless the installed versions match these pins. `test` adds test and lint tools.
- **cupy**, **finch**, **galley**, **pytorch**: optional frameworks (see [CONTRIBUTING.md](CONTRIBUTING.md#testing-other-frameworks)).

Most commands below assume they are run from the repository root.

## Running Benchmarks

The main entry point is `bin/run_benchmark.py`. By default it builds an ASV benchmark matrix using the built-in framework wrappers in `frameworks/`:

```bash
pixi run ./bin/run_benchmark.py
```

Useful runner options:

- `--tag suite-test`: run datasets tagged for CI-sized correctness/performance checks.
- `--tag suite-standard`: run canonical suite datasets.
- `--re REGEX`: include benchmark, generator, or dataset names matching a regex.
- `--no-re REGEX`: exclude matching benchmark, generator, or dataset names.
- `--metrics time peakmem`: collect one or both metrics.
- `--quick`: run each selected benchmark once.
- `--rounds 1`: use one timing round, retaining repeated measurements within it.
- `--measurement-timeout 60`: allow 60 seconds total for warmup and measurements,
  excluding setup and correctness checks.
- `--process-timeout 180`: give the ASV worker 180 seconds for setup, warmup,
  measurements, and teardown/checks.
- `--chunk-count N --chunk-index I`: split the selected parameter cases across
  multiple processes and isolate transient output under `chunk-I` directories.

For example:

```bash
pixi run ./bin/run_benchmark.py --tag suite-test --quick --process-timeout 30
pixi run ./bin/run_benchmark.py --tag suite-standard --metrics time peakmem
pixi run ./bin/run_benchmark.py --re bfs --no-re toy
```

Runner outputs are written under `.saps/outputs/`, including ASV result files and cached datasets.

## Competition Runs

Use `competition.config.json` to define the frameworks included in a competition
run.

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

## Configuration

The runner auto-detects `saps.conf.json` in the current directory, or you can pass one explicitly:

```bash
pixi run ./bin/run_benchmark.py --config path/to/saps.conf.json
```

The config file can set runner options and supported ASV environment fields. A small config for running only one framework in the current environment looks like:

```json
{
  "environment_type": "existing:same",
  "matrix": {
    "env_nobuild": {
      "SAPS_FRAMEWORK": ["frameworks/saps_numpy.py"],
      "SAPS_REPO_ROOT": ["."]
    }
  }
}
```

If no config is supplied, the runner uses a default matrix with the built-in NumPy, SciPy, and pydata/sparse wrappers.

## Custom Frameworks

To benchmark your own sparse framework, create a Python file that defines an `xp` variable. `xp` must be an instance of a `saps_framework.Framework` subclass. The runner loads framework wrappers from the `SAPS_FRAMEWORK` entries in the ASV matrix, so custom frameworks should usually be supplied through `saps.conf.json`:

```json
{
  "environment_type": "existing:same",
  "matrix": {
    "env_nobuild": {
      "SAPS_FRAMEWORK": ["/path/to/my_framework.py"],
      "SAPS_REPO_ROOT": ["."]
    }
  }
}
```

Then run:

```bash
pixi run ./bin/run_benchmark.py --config saps.conf.json --tag suite-test --quick
```

A framework wrapper is responsible for:

- `from_binsparse(array)`: convert SAPS `BinsparseFormat` inputs into framework arrays.
- `to_binsparse(array)`: convert framework outputs back into `BinsparseFormat`.
- `compute(array)` and `lazy(array)`: force or preserve evaluation as appropriate for the framework.
- `replace(arr, old, new)`: return an array with matching values replaced, including implicit sparse values; NaN matches NaN. Leave the input unchanged.
- `einsum(...)` and Array API operations used by benchmarks.
- `__getattr__`: commonly used to forward Array API calls to the wrapped module.

See `frameworks/saps_numpy.py`, `frameworks/saps_scipy.py`, and `frameworks/saps_sparse.py` for reference wrappers. Benchmark functions receive this wrapper as their first argument, conventionally named `xp`.


## Contributing Benchmarks

If you want to add a benchmark or generator, start with [CONTRIBUTING.md](CONTRIBUTING.md). It describes how to claim a benchmark, what counts as a benchmark function, what metadata and correctness evidence are required, how freshness works, how to choose dataset tags, and how the generative AI disclosure policy applies.
