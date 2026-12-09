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

- **default**: Includes the NumPy, SciPy, pydata/sparse, and GraphBLAS frameworks.
- **cupy**, **finch**, **galley**, **pytorch**, **scorch**: one environment per optional framework (see [CONTRIBUTING.md](CONTRIBUTING.md#testing-other-frameworks)).

## Running Benchmarks

Benchmarks can be run using the following command. Runner outputs, including ASV result files and cached datasets, are written under `.saps/outputs/`. 

```bash
pixi run ./bin/run_benchmark.py
```

The `--help` flag lists all runner options. Some example invocations are:

```bash
pixi run ./bin/run_benchmark.py --tag suite-test --quick --process-timeout 30
pixi run ./bin/run_benchmark.py --tag suite-standard --metrics time peakmem
pixi run ./bin/run_benchmark.py --re bfs --no-re toy
```

To run a competition, pass the `competition.config.json` config as input. 

```bash
pixi run ./bin/run_benchmark.py --config competition.config.json --metrics time peakmem
```

On a Slurm cluster, `scripts/submit-competition.sh` submits the competition as CPU and GPU job arrays and combines their results into one `results.json`.

## SAPS Config

`saps.conf.json` is not a complete ASV config file. It is a small SAPS runner config that is translated into an in-memory ASV config by `bin/run_benchmark.py`.

The ASV fields SAPS supports directly are:

- `environment_type`: ASV environment type for normal benchmark runs. 
- `install_command`: ASV install command list. 
- `pythons`: Python versions ASV should use when constructing environments.
- `saps_dir`: Directory where SAPS writes runner-owned outputs such as machine files and HTML. The SAPS default is `.saps`
- `env_dir`: Directory where ASV creates benchmark environments. The SAPS default is `.saps/results`.
- `results_dir`: Directory where ASV writes benchmark results. The SAPS default is `.saps/outputs/results`.
- `matrix`: ASV environment matrix. This includes package version requirements and listing SAPS frameworks.
- `include`: ASV explicit environment list. Use this when each environment needs its own dependency set, such as competition runs.
- `exclude`: ASV matrix exclusion rules.

```json
{
  "matrix": {},
  "exclude": [{"env_nobuild": {"SAPS_FRAMEWORK": null}}],
  "include": [
    {
      "python": "3.12",
      "req": {"numpy": "2.3", "scipy": "1.17.1"},
      "env_nobuild": {"SAPS_FRAMEWORK": "frameworks/saps_scipy.py"}
    }
  ]
}
```

## Custom Frameworks

To benchmark your own sparse framework, create a framework wrapper that inherits from `saps_framework.Framework`. The runner loads framework wrappers from the `SAPS_FRAMEWORK` entries in the config, so custom frameworks should usually be supplied through the config file.

```bash
pixi run ./bin/run_benchmark.py --config <config.json> --tag suite-test --quick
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
