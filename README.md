# SparseApplicationBenchmark

Sparse array programming frameworks, such as [SciPy](https://scipy.org) or [pydata/sparse](https://sparse.pydata.org/en/stable/), are getting more advanced. Because sparse performance depends heavily on input sparsity patterns and full application structure, we need realistic applications to make informed design decisions. This benchmark suite consists of applications written with collective operations, such as `+`, `*`, `sum`, and `reduce`, over sparse arrays.

The programs are adapted from real-world applications using a straightforward translation to an [array-programming](https://en.wikipedia.org/wiki/Array_programming#Array_languages) style. The standard benchmark function is plain Python using [Array API](https://data-apis.org/array-api/latest/API_specification/) functions, minimal control flow, and no framework-specific shortcuts.

We take inspiration from benchmark suites in the database community, such as [pandasbench](https://arxiv.org/abs/2506.02345), [Join Order Benchmark](https://dl.acm.org/doi/10.14778/2850583.2850594), and [TPC-H](https://www.tpc.org/tpch/).

## Installation

SparseApplicationBenchmark uses [pixi](https://pixi.sh) for its environments. To install the project with its data generation and test/development dependencies:

```bash
pixi install
```

## Running Benchmarks

Benchmarks can be run using the following command. Runner outputs, including ASV result files and cached datasets, are written under `.saps/outputs/`. 

```bash
pixi run ./bin/run_benchmark.py
```

To run a competition, pass the `competition.config.json` config as input. 

```bash
pixi run ./bin/run_benchmark.py --config competition.config.json --metrics time peakmem
```

> [!WARNING]
> Running a full competition serially on a single core takes about 1000 hours of compute. Use the [Slurm scripts](scripts/submit-competition.sh), or split the run across processes with `--chunk-count` and `--chunk-index`.

### Configuration File

SAPS config files specify metadata specific to the benchmark run. These files are not complete ASV config files. `bin/run_benchmark.py` translates it into an in-memory ASV config, filling in fields such as `repo`, `benchmark_dir`, and `html_dir` itself. Any ASV fields within the config file are passed through as is ([ASV configuration reference](https://asv.readthedocs.io/en/stable/asv.conf.json.html)).

SAPS-specific settings:

- **Runner options**: any `bin/run_benchmark.py` option can be set using its name with underscores
- **Framework variables**, set in `env_nobuild`:
  - _SAPS_FRAMEWORK_: path to the framework wrapper
  - _SAPS_REPO_ROOT_: repository root
  - _SAPS_FRAMEWORK_NAME_: framework name 
  - _SAPS_DEVICE_: `cpu` (default) or `gpu`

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

To benchmark your own sparse framework, create a framework wrapper that inherits from `saps_framework.Framework`. The runner loads framework wrappers from the _SAPS_FRAMEWORK_ entries in the config, so custom frameworks should usually be supplied through the config file.

```bash
pixi run ./bin/run_benchmark.py --config <config.json> --tag suite-test --quick
```

See `frameworks/saps_numpy.py`, `frameworks/saps_scipy.py`, and `frameworks/saps_sparse.py` for reference wrappers. Benchmark functions receive this wrapper as their first argument, conventionally named `xp`.


## Contributing Benchmarks

If you want to add a benchmark or generator, start with [CONTRIBUTING.md](CONTRIBUTING.md). It describes how to claim a benchmark, what counts as a benchmark function, what metadata and correctness evidence are required, how freshness works, how to choose dataset tags, and how the generative AI disclosure policy applies.
