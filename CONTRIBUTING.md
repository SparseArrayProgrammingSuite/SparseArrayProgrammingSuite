# SparseAutoschedulingBenchmark: Contributing Guide

Thank you for your interest in contributing! Please read the following guidelines to help us maintain a high-quality, collaborative codebase.

## Code of Conduct

We adhere to the [Python Code of Conduct](https://policies.python.org/python.org/code-of-conduct/).

## Collaboration Practices

For those who are new to the process of contributing code, welcome! We value your contribution, and are excited to work with you. GitHub's [pull request guide](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request) will walk you through how to file a PR.

Most importantly: Before implementing a benchmark, claim it! File a GitHub issue describing which application you want to benchmark, include links to relevant source code, and assign yourself to the issue if possible so that others know you're working on that benchmark.

Please follow the [SciML Collaborative Practices](https://docs.sciml.ai/ColPrac/stable/) and [GitHub Collaborative Practices](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/getting-started/helping-others-review-your-changes) guides to help make your PR easier to review.

In this repo, please use the convention <initials>/<branch-name> for pull request branch names, e.g. ms/scheduler-pass.
This way in bash when you type your initials git checkout ms/ and <tab> you can see all your branches. We will use other names for special purposes.

## Benchmark/Dataset Contribution Process

Before implementing a benchmark, claim it. Pick an unclaimed benchmark issue, or open a new issue describing the application you want to add. Include links to the paper, source code, pseudocode, textbook section, or other primary reference you plan to translate. Be specific: line numbers, figure numbers, and section numbers help reviewers understand what you are implementing.

After you claim a benchmark:

1. Comment on the issue registering your intent to implement it.
2. Mark or ask a maintainer to mark the issue as claimed.
3. Open a draft pull request early, even if it only has a small hard-coded input.
4. Request review when the benchmark function and initial tests are ready.
5. Add larger or more realistic generators after the benchmark function is reviewed. This may be a separate PR.

Benchmark claims expire after one month without visible progress, so others can pick up stalled work.

## What Counts As A Benchmark

A complete benchmark contribution includes:

- A benchmark function: the sparse array program being measured.
- One or more generators: deterministic ways to produce inputs for that benchmark.
- Datasets: named generator configurations representing specific benchmark runs.
- Metadata: authors, references, a description, implementation notes, concepts, suites, AI disclosure, and the data license of each generator, or of a dataset that overrides it. Each benchmark also states its correctness check: how its output is verified, and the optimizations that allows.
- Correctness tests: evidence that the benchmark computes the intended result.
- A rationale: evidence that the problem and selected data are representative or useful.

Good benchmarks are adapted from real applications, papers, textbooks, or established benchmark suites. The goal is not to create tiny kernels in isolation; the goal is to preserve the shape of realistic sparse array programs in a form that many frameworks can run.

## Benchmark Function Requirements

Benchmark functions should be plain Python functions whose first argument is the framework wrapper, conventionally named `xp`. The wrapper represents the sparse array framework being tested, such as NumPy, SciPy, pydata/sparse, or another implementation.

The benchmark method takes `xp`, then the generator's `meta`, then one named parameter per input array, in the order the generator produces them. It returns a single output directly or several as a tuple:

```python
def benchmark(self, xp, meta, A, b, x0):
    ...
    return x
```

Every benchmark function has a fixed parameter list. If the inputs differ between datasets, there are two ways to keep it that way:

- **Split the benchmark by hand** when there are only a few distinct signatures.
- **Generate the function per dataset** when every dataset needs its own signature. Override `Generator.generate_benchmark_function(dataset, problem, benchmark)` to return a function `benchmark(xp, meta, *inputs)` built from the dataset's metadata with `saps.codegen.define_function`. SAPS calls this during setup, so it isn't timed. The default returns the benchmark's own `benchmark` method unchanged. Subgraph matching (one parameter per query matrix), weighted model counting (`B, W1, ..., Wn`) and model counting generate their functions this way, and their benchmark classes' `benchmark` methods only raise. ODE generators use the same hook: each generator supplies a literal `derivative_source` string, and each solver's `benchmark_source` pastes it into an f-string template at every derivative evaluation.

`*data_args` remains available as a last resort, after any fixed leading inputs: `def benchmark(self, xp, meta, *data_args)`.

Benchmark functions should:

- Use Array API style operations through `xp`.
- Write indexed assignment `x[idx] = y` as `x = xp.at(x, idx).set(y)`. Some frameworks' arrays are immutable, so `set` may return a new array rather than updating `x`; always use its result.
- Use basic Python syntax, including `for`, `while`, and `if` when needed.
- Avoid framework-specific shortcuts that only one implementation can support.
- Avoid file I/O, threads, networking, global mutable state, recursion, and non-determinism.
- Be self-contained: write helper logic inline in the benchmark body rather than calling module-level functions, `self` methods, nested functions, or lambdas. Source-level compilers only see the benchmark function's own source.
- Convert input `BinsparseFormat` values to framework arrays during setup, not inside the measured function body.
- Return framework arrays that SAPS can convert back to `BinsparseFormat`, as `return x` or `return x, y` rather than a list.

Prefer clear translations over clever rewrites. If the original application uses a sparse matrix expression, preserve that structure unless a small adaptation is needed to fit the Array API style.

## Generators And Datasets

A `Generator` owns the logic for producing related datasets. A `Dataset` is one named run configuration for a generator. Generators should produce `DataInstance` objects containing:

- `inputs`: input arrays in `BinsparseFormat`.
- `meta`: non-array scalar or structured metadata needed by the benchmark.
- `ref_outputs`: expected output arrays, when available.
- `ref_meta`: expected non-array output metadata, when available.

Generators should be deterministic. If random data is needed, use fixed seeds and record enough metadata to reproduce the dataset. Large generated datasets should be cacheable through the storage backend unless there is a specific reason to opt out.

Every generator declares the license of its data in a `license` property, returning a constant from `saps/licenses.py`. A `License` holds an SPDX expression, a `Ref` to where the license was found, the `date_accessed` on which it was read there, whether the terms make the data `redistributable`, and `notes` recording what the source says and any caveats. Data synthesized by SAPS code uses `licenses.SAPS`. For a new external source, find its license on the source's own pages and add a constant; use `AND` when one dataset combines data under several licenses, and `LicenseRef-<name>` for terms with no SPDX identifier. If no license can be found, make the constant `None` and say in a comment where you looked and when. A license file on a repository that only redistributes someone else's data does not count. When some of a generator's datasets come from a differently licensed source, those datasets override the dataset `license` property; it defaults to `INHERIT`, which takes the generator's license, and `Generator.dataset_license(dataset)` gives the license that applies. A `ReferenceGenerator` returns its source generator's license, and a `ReferenceDataset` its wrapped dataset's.

Concrete generators must be reachable from a benchmark so metadata, freshness checks, and dataset caching can discover them. If a generator is intentionally standalone data plumbing rather than part of a runnable benchmark, wrap it in a small `ShellBenchmark`: implement only the `generator` property and let the shell expose the generator under a `{generator.name}_shell` benchmark record. Put the generator in the `shell` suite so `--cache-datasets` prepares its data; reference generators are in it already.

A generator whose inputs come from a cached shell generator stays uncached, so each shared input is stored once. Put its expensive parts, such as reference outputs or a factored preconditioner, in a sibling `ReferenceGenerator` subclass: its `datasets` wrap the generator's own in `ReferenceDataset`, its `generate` returns a `DataInstance` holding only those parts, and the generator's `generate` merges in `XReferenceGenerator().cached_generate(ReferenceDataset(dataset))`. Give the reference generator its own `ShellBenchmark` so dataset caching prepares it.

Each shell generator's `datasets` list is its complete, manually maintained inventory. Fetch functions must look up the requested dataset in that list and raise an error if it is absent; they must never construct an unlisted dataset on demand. Add new source datasets to the shell list before referencing them from another benchmark, then regenerate metadata and prepare the cache. SuiteSparse shell datasets store each matrix with all its RHS vectors once; select RHS columns in uncached benchmark generators.

## Style Guide

These conventions keep benchmark code, metadata, and filenames predictable.

### Code

- Prefer repetitive literals over helpers or clever enumeration. Write each dataset's name and pretty name where the dataset is constructed. A dataset class may derive them from its own fields (for example `source_name` and `source_seed`) when every instance follows the same pattern.
- Renames do not need to stay backward compatible. Update every reference instead of keeping aliases or old-name shims.

### Abbreviations

Use an acronym in a name only when the field uses it on its own as the method's name: `bfs`, `msbfs`, `mssp`, `cg`, `pcg`, `gmres`, `lsqr`, `ccsd`, `cp_als`, `hosvd`, `dae_bdf`, `gcn`, `lp`, `lth`, `mcl`, `mri`, `rqc`, `sddmm`, `ann`, `jl`, `rk4`. Spell everything else out (`connected_components`, `particle_simulation`, `matrix_multiplication`), and never truncate words. Proper names stay as written: `pagerank`, `fastsv`, `simhash`, and data collections such as SNAP, GAP, FROSTT, OGB, SuiteSparse, and OpenML.

### Names

- Benchmark: the method in snake_case, such as `bellman_ford`, `cg_jacobi`, or `cp_als_3d`.
- Generator: `<benchmark>_<source>`, such as `bfs_test`, `bfs_snap`, or `cg_suitesparse`. A generator shared by several benchmarks uses their family prefix (`ode_rc`, `cp_als_frostt`, `hosvd_dense`).
- Shell generator: `<collection>_<kind>`, such as `snap_graph` or `suitesparse_matrix`; its benchmark is `<generator>_shell`. Don't use the bare collection name: prepared datasets are cached under `<cache>/<generator>/`, and downloaders keep raw files under `<cache>/<collection>/`.
- Reference generator: `<generator>_reference`, such as `bfs_snap_reference`, for the cached expensive parts of an uncached generator's instances; its benchmark is `<generator>_reference_shell`.
- Dataset from a collection: the collection's own ID (`soc-Epinions1`, `HB/ash219`, `GAP-road`, `ogbn-arxiv`, `Track1_MC/random_mc_1`). Variants add a suffix: `_seed3`, `_src4795720`, `_rhs1`.
- Synthetic or test dataset: a short snake_case description with no `test_` or benchmark prefix (`two_node_cycle`, `3x3_tridiagonal`).
- Dataset names must not contain `.`, which separates the generator and dataset in ASV parameters.

### Pretty Names

Pretty names spell out each acronym in the name and follow it with the acronym in parentheses: `bfs` is "Breadth-First Search (BFS)" and `cg` is "Conjugate Gradient (CG)". Collection names stay as written.

- Benchmark: the method, with no "Algorithm" or "Benchmark" suffix.
- Generator: the benchmark's pretty name followed by the source ("Breadth-First Search (BFS) SNAP", "Conjugate Gradient (CG) Test"), with no "Generator" or "Inputs" suffix.
- Dataset: a label for the instance alone. Collection datasets use their ID with any variant in parentheses ("soc-Epinions1 (Seed 3)", "HB/orani678 (Right-Hand Side (RHS) 1)"). Synthetic datasets use title case ("Two Node Cycle").

### Classes And Files

- A class is its CamelCase name plus a suffix, with acronyms capitalized: `bfs` becomes `BFSBenchmark`, `bfs_snap` becomes `BFSSNAPGenerator`, `bfs_snap_reference` becomes `BFSSNAPReferenceGenerator`, and `snap_graph_shell` becomes `SNAPGraphShellBenchmark`.
- A dataset class is named for its benchmark (`BFSDataset`), adding the source when a module has several (`MatrixMultiplicationDenseDataset`). Collection datasets are named for the collection (`SNAPDataset`, `SuiteSparseDataset`).
- A module is named for its benchmark (`src/saps/benchmarks/bfs.py`). A module with several benchmarks takes their family name (`cp_als.py`, `ode.py`, `pcg.py`), and a shell module takes its generator's name (`snap_graph.py`).

## Correctness Tests

Every benchmark needs correctness evidence. Acceptable approaches include:

- Compare against a trusted package or reference implementation.
- Provide at least three hand-checkable examples covering different cases.
- Write an output checker when exact output equality is not the right criterion.

Prefer tests that exercise edge cases: empty inputs, singletons, disconnected graph components, repeated labels, symmetric/asymmetric structure, dense fallbacks, and shape corner cases when they are relevant to the problem.

## Metadata, Tags, And Concepts

Datasets represent one run of a benchmark. Generators group similar data-generation logic. Benchmarks are the algorithms being run.

Tags can be applied to datasets, generators, or benchmarks. If a generator or benchmark is tagged, its datasets inherit that tag.

Suites are listed by name in `suites`, and each one becomes a `suite-<name>` tag (for example, the `test` suite is selected with `--tag suite-test`). Common suites include:

- `test`: datasets that run in CI and cover dense/sparse cases, different sizes, and code paths.
- `standard`: canonical datasets in the suite.
- `standard-long`: canonical datasets that take hours each to prepare, such as the GAP graphs. They stay out of `standard`, and `--cache-datasets` skips them unless selected with `--tag suite-standard-long`; references of these datasets join this suite too.
- `shell`: shell and reference generators, whose data other datasets read.
- `trace`: datasets whose operation behavior should be traced into `statistics.json`.

`--cache-datasets` caches and uploads only datasets in `standard`, `standard-long`, `shell` or `test`, counting suites inherited from their generator or benchmark. Tracing and training read cached data, so a dataset in `trace` or `train` must also be in `standard`. To de-list a dataset, for example because its data has no license that allows redistribution, keep it in the code but in none of these suites; a de-listed shell or reference generator returns `[]` from `suites`.

Each benchmark also lists two suites that classify it, one by application and one by computational character:

- Application: `graphs`, `counting`, `solvers`, `timestepping`, `data-analytics`, `image-processing`, `machine-learning`, or `quantum`.
- Computational character: `iterative-fixed` (iterations over a fixed sparsity pattern), `iterative-dynamic` (iterations whose sparsity pattern changes), `semiring-fixpoints` (semiring products iterated to a fixpoint), `boolean-tensor-networks` (Boolean or counting contractions), `numeric-tensor-networks` (floating-point contractions), or `feed-forward` (a single pass with no iteration).

For example, `--tag suite-graphs` selects the graph benchmarks and `--tag suite-feed-forward` the feed-forward ones. Microkernels use the `microkernel` suite instead.

Use ACM CCS XML to describe problem domains. Paste the XML into `concepts`, and SAPS generates lowercase hyphenated topic tags prefixed with `concept-`, such as `concept-applied-computing`, `concept-physical-sciences-and-engineering`, or `concept-aerospace`.

Every benchmark, generator, and dataset provides `concepts`. Use `"<ccs2012></ccs2012>"` as a stub until you have a classification. You can use the [ACM CCS 2012 generator](https://dl.acm.org/ccs/ccs.cfm), copy its XML output, and paste it in as `concepts`:

```python
@property
def concepts(self) -> str:
    return """
    <ccs2012>
      <concept>
        <concept_desc>Applied computing~Physical sciences and engineering~Aerospace</concept_desc>
      </concept>
    </ccs2012>
    """
```

Manual suite tags are written to `metadata.json` under `suites`. Topic tags generated from ACM CCS XML are written under `topics`. Generated `tags` combine suites, topics, inherited parent tags, and any fresh trace-derived statistics tags folded in during metadata generation. Statistics tags always describe the whole benchmark: a fresh trace of any one of its datasets tags the benchmark, and therefore every generator and dataset under it.

## Problem Quality Tags

These tags describe the general character of a problem, and are generated programatically by running --trace-statistics:

- `feature-high-dimensional`: 5 or more dimensions in a tensor.
- `feature-tensor`: 3 or more dimensions in a tensor.
- `feature-large-query`: 5 or more operands on one line.
- `feature-elementary-ops`: PEMDAS-only.
- `feature-transcendental-ops`: contains sin, cos, pow, exp, or related operations.
- `feature-shape-ops`: reshape, concat, transpose, squeeze, or similar operations.
- `feature-linalg-ops`: contains `xp.linalg` or solver-like operations. `dot` is okay.
- `feature-fancy-ops`: min, max, and, or, shift, or similar operations.
- `feature-index-ops`: contains indexing.
- `feature-nonzero-fill`: uses a fill value other than zero.
- `feature-dense`: exclusively dense problems.
- `feature-hypersparse`: contains hypersparsity, such as `nnz << n` for a dimension.
- `feature-dynamic-sparsity`: sparse-sparse interactions may change the sparsity pattern.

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
- Remote storage: every manifest record must point to an object that exists in the S3 development bucket.
- Zenodo: the latest record of every `standard` and `shell` generator in the [`array` community](https://zenodo.org/communities/array/) holds the manifest's data and reads back correctly.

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

If you run the uploader locally, use the same generate-pinned environment that CI uses:

```bash
pixi install
REMOTE_STORAGE_BACKEND=s3 \
REMOTE_STORAGE_BUCKET=sparse-array-programming-suite \
pixi run ./bin/run_benchmark.py --cache-datasets
```

Dataset digests should be content hashes of serialized data. Freshness records belong in manifest metadata; they should not force a new remote object when the data bytes have not changed.

## Publishing Datasets To Zenodo

`bin/upload_zenodo.py` publishes the cached datasets of the `standard` and `shell` suites, except `standard-long`, to Zenodo, one record per generator. Each record holds two files: `<generator>.zip`, an uncompressed zip whose files sit at their storage paths, `<generator>/<dataset>/<digest>.bsp.h5`, and `<generator>.index.json`, which gives each storage path's byte offset and size in the zip, so one dataset can be read without downloading the whole zip. A record's version is not a saps release number but a content hash: the SHA-256 of the zip's file names, sorted and each followed by a newline (`unzip -Z1 <generator>.zip | LC_ALL=C sort | sha256sum`). The names hold each file's digest, so a generator's record gets a new version exactly when its data changes, and a saps release's manifest determines the version of each record it uses. Records belong to the [ArrayProgrammingSuite community](https://zenodo.org/communities/array/), where each carries the keyword `saps-generator:<generator>`; that is how the uploader and the freshness tests find them, so the repository keeps no list of records.

The uploader stops if any of these datasets has a license that does not allow redistribution, and it skips a generator until every one of its datasets has a fresh manifest record, so run it after a refresh. It finds each file in the cache, downloading it through the storage backend if needed, publishes a new version of each generator's record whose version changed, or a new record in the community, and reads the record back. It never changes `manifest.json`. Later versions inherit their record's community. The community's owners and curators add new records directly; for anyone else, the uploader stops after publishing a new record until a curator accepts it, since it could not find the record otherwise. An interrupted upload resumes a pending new version, but a new record's leftover draft must be deleted on Zenodo.

Without `--publish`, it prints the plan. Publishing needs an access token from your Zenodo account settings, and cannot be undone, so try it on the sandbox first with a sandbox token (message willow for access to the sandbox array community or create a new one and pass it in with `--community`):

```bash
ZENODO_TOKEN=$(<~/.zenodo-sandbox-token) pixi run ./bin/upload_zenodo.py --publish \
  --server https://sandbox.zenodo.org\
  --generator ode_slicot
ZENODO_TOKEN=$(<~/.zenodo-token) pixi run ./bin/upload_zenodo.py --publish
```

Benchmark runs read datasets from these records by default, through the read-only `zenodo` storage backend, so a release whose data is not published cannot run its standard benchmarks. The freshness tests, which the publish workflow runs, fail until every generator's current data is published.

## Testing Other Frameworks

The default pixi environment installs the NumPy, SciPy, pydata/sparse, smart, tagger and GraphBLAS frameworks, which data generation uses for reference solutions. `pixi.toml` defines an environment for each of the others (CuPy, Finch, Galley, PyTorch, Scorch). Each environment's task runs that framework's tests and every `suite-test` dataset under it, in one process:

```bash
pixi run test-finch
pixi run test-finch -k bellman_ford
```

PyTorch tests skip in the default environment and run under `pixi run test-pytorch`. Tests that cover several frameworks get their PyTorch cases in `tests/test_pytorch.py`, which imports them and reruns them against a PyTorch `xp` fixture.

The CuPy environment needs Linux with an NVIDIA GPU and uses CUDA 12, the last CUDA release that targets V100s. Scorch on macOS needs Homebrew's OpenMP headers (`brew install libomp`).

## Tracing

Tracing runs selected benchmark cases with `frameworks/saps_tagger.py`. The tagger records observed array operations and sparsity-relevant behavior, then writes those derived tags to `statistics.json`.

A dataset is selected for tracing when the benchmark, generator, or dataset is in the `trace` suite (tagged `suite-trace`). Use `trace` for representative datasets that should describe the benchmark's operation mix. Avoid tracing huge datasets unless their scale is necessary for the behavior being observed.

Tracing should not change the semantics of a benchmark. It is a metadata pass over selected benchmark executions.

## Generative AI Policy

Generative AI tools may be used to clarify concepts, find bugs, explain errors, or help write tests. Do not use generative AI to write the benchmark function itself. The validity of this benchmark suite depends on benchmark functions being human translations of real applications by contributors who understand the source problem.

Benchmark files must disclose:

- The benchmark authors.
- An assertion that generative AI was not used to construct the benchmark function.
- How generative AI was used, if at all, for tests, generators, documentation, debugging, or other supporting code.

Written communication in issues, pull requests, reviews, presentations, and project channels should reflect your own understanding. If something is unclear, say so directly.

## Credit And Authorship

The code is MIT licensed. Contributors are listed with the code they write. Contributors whose benchmarks are merged are acknowledged by the project. Contributors who make serious attempts that do not merge may still be credited separately.

For research-credit contributors, course-specific requirements, grading, and paper authorship policies are set by the instructors or maintainers. As a general guideline, contributors who complete at least three benchmark issues may be invited to contribute text to a future paper and be listed as authors, subject to the active course or project policy.

## Finding Benchmark Ideas

Good sources include:

- Application source code on GitHub or Kaggle.
- Existing sparse, tensor, graph, solver, simulation, or machine-learning benchmark suites.
- Textbooks and papers with clear pseudocode.
- Reference implementations from application domains.

Useful starting points:

- How to read a paper: <https://web.stanford.edu/class/cs245/readings/how-to-read-a-paper.pdf>
- GraphBLAS math: <https://www.mit.edu/~kepner/GraphBLAS/GraphBLAS-Math-release.pdf>
- Einsum notes: <https://rockt.ai/2018/04/30/einsum>
- NumPy learning resources: <https://numpy.org/learn/>
- CombBLAS examples: <https://github.com/PASSIONLab/CombBLAS/tree/master>
- Cyclops Tensor Framework examples: <https://github.com/cyclops-community/ctf/tree/master/examples>
- LAGraph algorithms: <https://github.com/GraphBLAS/LAGraph/tree/stable/src/algorithm>
- GraphBLAS notebooks: <https://github.com/python-graphblas/python-graphblas/tree/main/notebooks>
- Iterative methods: <https://www-users.cse.umn.edu/~saad/IterMethBook_2ndEd.pdf>

## Pre-commit Hooks

Pull requests must pass some formatting, linting, and typing checks before we can merge them. These checks can be run automatically before you make commits, which is why they are sometimes called "pre-commit hooks". We use [pre-commit](https://pre-commit.com/) to run these checks.

To run pre-commit hooks manually:
```bash
pixi run pre-commit run -a
```

## Testing

SparseAutoschedulingBenchmark uses [pytest](https://docs.pytest.org/en/latest/) for testing. To run the tests:

```bash
pixi install
pixi run pytest
```

- Tests are located in the `tests/` directory at the project root.
- Write thorough tests for your new features and bug fixes.

### Optional Static Type Checking

Pytest runs mypy to check for type errors, so you shouldn't need to run it manually. In case you do need to run mypy manually, you can do so with:

```bash
pixi run mypy ./src/
```

### Regression Tests
pytest-regression is used to ensure that compiler outputs remain consistent across changes, and to better understand the impacts of compiler changes on the test outputs. To regenerate regression test outputs, run pytest with the `--regen-all` flag. Those who are curious can consult the [`pytest-regression` docs](https://pytest-regressions.readthedocs.io/en/latest/overview.html#using-data-regression).

**If you find an error or unclear section, please fix it or open an issue.**
