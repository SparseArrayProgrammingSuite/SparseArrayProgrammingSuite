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

## Running Benchmarks

The main entry point is `bin/run_benchmark.py`. By default it builds an ASV benchmark matrix using the built-in NumPy, SciPy, and pydata/sparse wrappers in `frameworks/`:

```bash
pixi run ./bin/run_benchmark.py
```

The `--help` flag list all runner options. Some example invocations are:

```bash
pixi run ./bin/run_benchmark.py --tag suite-test --quick --process-timeout 30
pixi run ./bin/run_benchmark.py --tag suite-standard --metrics time peakmem
pixi run ./bin/run_benchmark.py --re bfs --no-re toy
```

Runner outputs are written under `.saps/outputs/`, including ASV result files and cached datasets.

## Competition Runs

Use `competition.config.json` to define the frameworks included in a competition run.

```bash
pixi run ./bin/run_benchmark.py \
  --config competition.config.json \
  --metrics time peakmem
```

## Custom Frameworks

To benchmark your own sparse framework, create a framework wrapper that inherits from `saps_framework.Framework`. The runner loads framework wrappers from the `SAPS_FRAMEWORK` entries in the ASV matrix, so custom frameworks should usually be supplied through `saps.conf.json`:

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
