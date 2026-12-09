#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import logging
import math
import os
import re
import signal
import tempfile
from pathlib import Path

import asv.runner
from asv.benchmarks import Benchmarks
from asv.commands.setup import Setup
from asv.config import Config
from asv.console import log
from asv.environment import ExistingEnvironment, get_environments
from asv.machine import Machine
from asv.repo import get_repo
from asv.results import Results, get_filename
from asv.runner import run_benchmarks
from asv.util import TIMEOUT_RETCODE

from saps.benchmark_status import parameter_statuses
from saps.generate_environment import check_generate_environment
from saps.storage import (
    DEFAULT_CACHE_DIR,
    DEFAULT_REMOTE_STORAGE_BACKEND,
    DEFAULT_REMOTE_STORAGE_BUCKET,
    build_storage_backend,
)

logging.basicConfig(level=logging.INFO)

# ASV keeps one exit code per benchmark, the last nonzero one among its
# parameters, so each parameter's goes into its own output, which ASV labels.
# (This lives here rather than in saps.benchmark_status, which every dataset's
# freshness covers.)
EXIT_STATUS_PREFIX = "saps: exit status "

# --cache-datasets prepares only datasets in these suites, by their own tag or
# one inherited from their generator or benchmark. Shell benchmarks are in the
# shell suite, so the shared data that other datasets read is prepared too. A
# dataset in none of them, such as one de-listed for its license, is never
# cached or uploaded. standard-long stays out unless selected with --tag.
CACHED_SUITE_TAGS = frozenset(
    {"suite-standard", "suite-standard-long", "suite-shell", "suite-test"}
)


def report_exit_statuses(spawner):
    """Make an ASV spawner append each failing process's exit status to its output.

    ASV reports a process killed by a signal as minus the signal number. Process
    timeouts already report themselves in the output.
    """
    run = spawner.run

    def run_reporting_exit_status(*args, **kwargs):
        out, errcode = run(*args, **kwargs)
        if errcode not in (0, TIMEOUT_RETCODE):
            out += f"\n{EXIT_STATUS_PREFIX}{errcode}\n"
        return out, errcode

    spawner.run = run_reporting_exit_status
    return spawner


def _patch_get_spawner(get_spawner):
    if getattr(get_spawner, "saps_reports_exit_statuses", False):
        return get_spawner  # This script was loaded again (as tests do).

    def get_spawner_reporting_exit_statuses(*args, **kwargs):
        return report_exit_statuses(get_spawner(*args, **kwargs))

    get_spawner_reporting_exit_statuses.saps_reports_exit_statuses = True  # type: ignore[attr-defined]
    return get_spawner_reporting_exit_statuses


asv.runner.get_spawner = _patch_get_spawner(asv.runner.get_spawner)


def statuses_with_exit_codes(params, values, output, selected=None) -> list[dict]:
    """parameter_statuses, plus the exit status of each parameter's failed process."""
    records = parameter_statuses(params, values, output, selected)
    labeled = set()
    exit_codes = {}
    label = ""
    for line in (output or "").splitlines():
        if line.startswith("For parameters: "):
            label = line.removeprefix("For parameters: ")
            labeled.add(label)
        elif line.startswith(EXIT_STATUS_PREFIX):
            with contextlib.suppress(ValueError):
                exit_codes[label] = int(line.removeprefix(EXIT_STATUS_PREFIX))
    for record in records:
        # Unlabeled output belongs to every parameter, as in parameter_statuses.
        label = ", ".join(record["parameters"])
        exit_code = exit_codes.get(label if label in labeled else "")
        if exit_code is not None:
            record["exit_code"] = exit_code
            if exit_code < 0:
                with contextlib.suppress(ValueError):
                    record["signal"] = signal.Signals(-exit_code).name
    return records


_MEMORY_UNITS = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


def _parse_memory_limit(value: str) -> int:
    """Parse a memory size like '8G', '512M', or a plain byte count into bytes."""
    text = value.strip().upper().removesuffix("B")
    unit = text[-1] if text and text[-1] in _MEMORY_UNITS else ""
    number = text[: -1 if unit else len(text)]
    try:
        scaled = float(number) * _MEMORY_UNITS[unit]
    except (ValueError, KeyError):
        raise argparse.ArgumentTypeError(f"Invalid memory size: {value!r}") from None
    if scaled <= 0:
        raise argparse.ArgumentTypeError("Memory limit must be positive")
    return int(scaled)


def _timeout_message(process_timeout: float, measurement_timeout: float | None) -> str:
    message = f"Using process timeout: {process_timeout} seconds"
    if measurement_timeout is not None:
        message += (
            f"; measurement timeout: {measurement_timeout} seconds "
            "for warmup and measurements"
        )
    return message


def format_results(results: Results, benchmarks: Benchmarks) -> dict:
    """Return a JSON-serializable snapshot of benchmark results."""
    entries: dict[str, dict] = {}
    for name in sorted(results.get_all_result_keys()):
        benchmark = benchmarks.get(name)
        params = benchmark["params"] if benchmark is not None else []
        entries[name] = {
            "result": results.get_result_value(name, params),
            "stats": results.get_result_stats(name, params),
            "samples": results.get_result_samples(name, params),
            "duration_seconds": results.duration.get(name),
            "started_at": results.started_at.get(name),
            "errcode": results.errcode.get(name),
            "stderr": results.stderr.get(name),
            "parameter_statuses": statuses_with_exit_codes(
                params,
                results.get_result_value(name, params),
                results.stderr.get(name),
                benchmarks.benchmark_selection.get(name),
            ),
        }

    return {
        "commit_hash": results.commit_hash,
        "date": results.date,
        "env_name": results.env_name,
        "env_vars": results.env_vars,
        "params": results.params,
        "result_count": len(entries),
        "results": entries,
    }


def _run_asv_benchmarks(
    benchmarks,
    environments,
    machine_params,
    commit_hash,
    commit_date,
    process_timeout,
    show_stderr,
    quick,
    install_project=None,
    results_dir=None,
    print_results=False,
    resume=False,
    rounds=None,
):
    extra_params = {"timeout": process_timeout}
    if rounds is not None:
        extra_params["rounds"] = rounds
    failed = 0
    for env in environments:
        params = dict(machine_params.__dict__)
        params["python"] = env.python
        params.update(env.requirements)

        results = Results(
            params=params,
            requirements=env.requirements,
            commit_hash=commit_hash,
            date=commit_date,
            python=env.python,
            env_name=env.name,
            env_vars=env.env_vars,
        )

        selected_benchmarks = benchmarks
        if resume:
            results.load_data(results_dir)
            selected_benchmarks = _filter_missing_results(benchmarks, results)
        if not selected_benchmarks:
            continue

        Setup.perform_setup([env], parallel=1)
        if install_project is not None:
            conf, repo = install_project
            env.install_project(conf, repo, commit_hash)

        run_benchmarks(
            benchmarks=selected_benchmarks,
            env=env,
            results=results,
            show_stderr=show_stderr,
            quick=quick,
            extra_params=extra_params,
        )
        failed += sum(
            1 for errcode in results.errcode.values() if errcode not in (None, 0)
        )
        if print_results:
            print("Results object:", results)
            print(
                json.dumps(format_results(results, benchmarks), indent=2, default=str)
            )
        if results_dir is not None:
            _save_results(
                results, results_dir, selected_benchmarks, machine_params, resume=resume
            )
    return failed


def _save_results(results, results_dir, benchmarks, machine_params, *, resume=False):
    filename = get_filename(
        results.params["machine"], results.commit_hash, results.env_name
    )
    path = Path(results_dir) / filename
    previous = json.loads(path.read_text()) if resume and path.exists() else {}
    details = previous.get("saps", {"machines": {}, "runs": []})
    if previous and "saps" not in previous:
        details["legacy_machine"] = {
            key: value
            for key, value in previous["params"].items()
            if key != "python" and key not in previous.get("requirements", {})
        }
    machine = dict(machine_params.__dict__)
    machine["machine"] = machine.pop("hostname", machine["machine"])
    machine_id = hashlib.sha256(
        json.dumps(machine, sort_keys=True).encode()
    ).hexdigest()
    details["machines"][machine_id] = machine
    for name, benchmark in benchmarks.items():
        parameters = list(itertools.product(*benchmark["params"]))
        selected = benchmarks.benchmark_selection[name]
        details["runs"].append(
            {
                "benchmark": name,
                "version": benchmark.get("version"),
                "parameters": [parameters[i] for i in selected]
                if selected is not None
                else parameters,
                "machine": machine_id,
                "errcode": results.errcode.get(name),
                "stderr": results.stderr.get(name),
                "started_at": results.started_at.get(name),
                "duration_seconds": results.duration.get(name),
                "parameter_statuses": statuses_with_exit_codes(
                    benchmark["params"],
                    results.get_result_value(name, benchmark["params"]),
                    results.stderr.get(name),
                    selected,
                ),
            }
        )
    # Publish the ASV data and diagnostics together, so concurrent combiners never
    # see a partially written result. Hidden staging directories are not combined.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".save-", dir=path.parent) as staging:
        results.save(staging)
        staged_path = Path(staging) / filename
        document = json.loads(staged_path.read_text())
        document["saps"] = details
        staged_path.write_text(json.dumps(document) + "\n")
        staged_path.replace(path)


def _load_metadata(metadata_path: Path) -> list[dict]:
    if not metadata_path.exists():
        raise RuntimeError(
            f"{metadata_path} does not exist; run generate metadata first with "
            "`pixi run ./bin/generate_metadata.py`."
        )
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    return document.get("benchmarks", [])


def _filter_metadata(metadata: list[dict], dataset_predicate) -> list[dict]:
    filtered = []
    dataset_number = 0
    for benchmark in metadata:
        generators = []
        for generator in benchmark["generators"]:
            datasets = []
            for dataset in generator["datasets"]:
                if dataset_predicate(benchmark, generator, dataset, dataset_number):
                    datasets.append(dataset)
                dataset_number += 1
            if datasets:
                generators.append({**generator, "datasets": datasets})
        if generators:
            filtered.append({**benchmark, "generators": generators})
    return filtered


def _filter_missing_results(benchmarks: Benchmarks, results: Results) -> Benchmarks:
    filtered = benchmarks.filter_out(set())
    skips = set()
    for name in results.get_result_keys(benchmarks):
        values = results.get_result_value(name, benchmarks[name]["params"])
        selected = benchmarks.benchmark_selection[name]
        if selected is None:
            selected = range(len(values))
        missing = [index for index in selected if values[index] is None]
        if missing:
            filtered._benchmark_selection[name] = missing
        else:
            skips.add(name)
    return filtered.filter_out(skips)


def _metadata_to_asv_benchmarks(
    metadata: list[dict], benchmarks: Benchmarks, metrics: list[str]
):
    metadata_by_asv_id = {
        record["asv_ids"][metric]: record
        for record in metadata
        for metric in metrics
        if metric in record.get("asv_ids", {})
    }
    skips = []
    benchmarks._benchmark_selection = {}
    for name in benchmarks:
        bench_meta = metadata_by_asv_id.get(name)
        if bench_meta is None:
            skips.append(name)
            continue
        selected_params = {
            dataset["asv_param"]
            for generator in bench_meta["generators"]
            for dataset in generator["datasets"]
        }
        asv_params = benchmarks[name]["params"][0] if benchmarks[name]["params"] else []
        selection = [
            idx
            for idx, asv_param in enumerate(asv_params)
            if asv_param in selected_params
        ]
        if selection:
            benchmarks._benchmark_selection[name] = selection
        else:
            skips.append(name)
    return benchmarks.filter_out(set(skips))


def _load_saps_config(config: str | None) -> dict:
    config_file = Path(config) if config else Path("saps.conf.json")
    if not config_file.exists():
        return {}
    with open(config_file) as f:
        return json.load(f)


def _apply_config_args(parser: argparse.ArgumentParser, args, config: dict) -> None:
    for action in parser._actions:
        if not action.option_strings or action.dest in {"config", "help"}:
            continue
        if action.dest not in config:
            continue
        if getattr(args, action.dest) == parser.get_default(action.dest):
            setattr(args, action.dest, config[action.dest])


def _resolve_path_values(values):
    if isinstance(values, list):
        return [str(Path(value).resolve()) for value in values]
    if values is not None:
        return str(Path(values).resolve())
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SAPS benchmarks")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to saps.conf.json (default: auto-detect)",
    )
    parser.add_argument(
        "--machine",
        default=None,
        help="Machine name to use (default: host name)",
    )
    parser.add_argument(
        "--saps-dir",
        default=None,
        help="Directory for SAPS runner-owned outputs (default: config or .saps)",
    )
    parser.add_argument(
        "--env-dir",
        default=None,
        help="Directory where ASV creates benchmark environments",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Directory where ASV writes benchmark results",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Run only dataset/metric entries missing from saved results.",
    )
    parser.add_argument(
        "--re",
        action="append",
        default=None,
        help=(
            "Regex benchmark filter (can be passed more than once, "
            "applies to datasets, generators, and benchmarks)"
        ),
    )
    parser.add_argument(
        "--no-re",
        action="append",
        default=None,
        help=(
            "Regex benchmark exclude filter (can be passed more than once, "
            "applies to datasets, generators, and benchmarks)"
        ),
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        help=(
            "SAPS tag include filter (can be passed more than once, "
            "applies to datasets, generators, and benchmarks)"
        ),
    )
    parser.add_argument(
        "--remote-storage-backend",
        default=None,
        help=(
            "Remote storage backend for datasets: zenodo, which reads the "
            "standard and shell datasets from their published Zenodo records and "
            "is the default; s3, the development backend, which holds every "
            "cached dataset, uploads them with AWS credentials (AWS_ACCESS_KEY_ID "
            "and AWS_SECRET_ACCESS_KEY), and is the default for --cache-datasets "
            "and --trace-statistics; or local."
        ),
    )
    parser.add_argument(
        "--remote-storage-bucket",
        default=None,
        help=(
            "Remote storage bucket name for the s3 backend. "
            f"The standard s3 bucket is '{DEFAULT_REMOTE_STORAGE_BUCKET}' "
            "(local backend will use this as a directory path; zenodo ignores it)."
        ),
    )
    parser.add_argument(
        "--cache-datasets",
        action="store_true",
        help=(
            "Skip benchmark execution. Instead, walk every "
            "(benchmark, generator, dataset) triple, generate the data, "
            "and cache it via the configured storage backend. Honors "
            "--re/--no-re/--tag/--no-tag filters."
        ),
    )
    parser.add_argument(
        "--trace-statistics",
        action="store_true",
        help=(
            "Run selected benchmark cases under ASV with the tagger framework "
            "and write generated dataset statistics tags to statistics.json. "
            "Honors --re/--no-re/--tag/--no-tag filters."
        ),
    )
    parser.add_argument(
        "--no-tag",
        action="append",
        # standard-long datasets take hours each to prepare, so they run only
        # when selected with --tag suite-standard-long.
        default=["suite-standard-long"],
        help=(
            "Exclude SAPS benchmarks that have any of these tags "
            "(can be passed more than once, applies to datasets, "
            "generators, and benchmarks; default: suite-standard-long, "
            "unless selected with --tag)"
        ),
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=("peakmem", "time"),
        default=("time",),
        metavar="METRIC",
        help="Benchmark metric(s) to run: peakmem and/or time. Defaults to time.",
    )
    parser.add_argument(
        "--show-stderr",
        action="store_true",
        help="Show stderr for benchmark runs",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run each benchmark only once",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="Timing rounds per benchmark; retains repeated samples within each round",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--process-timeout",
        type=float,
        default=None,
        help=(
            "ASV worker timeout in seconds, including setup, warmup, measurements, "
            "and teardown/checks (default: 180 seconds, or 5000 for caching)."
        ),
    )
    parser.add_argument(
        "--measurement-timeout",
        type=float,
        default=None,
        help=(
            "Total warmup and measurement time in seconds, excluding setup "
            "and checks (default: 60)."
        ),
    )
    parser.add_argument(
        "--memory-limit",
        type=_parse_memory_limit,
        default=None,
        metavar="SIZE",
        help=(
            "Maximum address space each benchmark process may use, e.g. '8G', "
            "'512M', or a plain byte count. Exceeding it raises MemoryError "
            "(recorded as a failure) instead of OOM-killing the machine. "
            "Enforced on Linux only (warns on macOS/Windows)."
        ),
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default=None,
        help=(
            "Only run framework environments for this device. An environment's "
            "device is its SAPS_DEVICE env_nobuild value (default: cpu). "
            "Runs every environment when omitted."
        ),
    )
    parser.add_argument(
        "--chunk-count",
        type=int,
        default=1,
        help=(
            "Split the selected benchmark datasets into this many chunks. "
            "Run one process per chunk with a distinct --chunk-index."
        ),
    )
    parser.add_argument(
        "--chunk-index",
        type=int,
        default=0,
        help="Zero-based chunk index to run when --chunk-count is greater than 1.",
    )
    args = parser.parse_args()

    saps_config_data = _load_saps_config(args.config)
    _apply_config_args(parser, args, saps_config_data)

    process_timeout = args.process_timeout
    if process_timeout is None:
        process_timeout = 5000 if args.cache_datasets else 180
    measurement_timeout = (
        args.measurement_timeout if args.measurement_timeout is not None else 60
    )
    for name, value in (
        ("process-timeout", process_timeout),
        ("measurement-timeout", measurement_timeout),
    ):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            parser.error(f"--{name} must be a positive finite number")
    if args.cache_datasets or args.trace_statistics:
        # Both write freshness-keyed outputs, which must come from pinned versions.
        check_generate_environment()
        measurement_timeout = None

    if args.rounds is not None and (type(args.rounds) is not int or args.rounds < 1):
        parser.error("--rounds must be a positive integer")
    if args.chunk_count < 1:
        parser.error("--chunk-count must be at least 1")
    if args.chunk_index < 0 or args.chunk_index >= args.chunk_count:
        parser.error("--chunk-index must be between 0 and --chunk-count - 1")
    if args.cache_datasets and args.remote_storage_backend == "zenodo":
        parser.error(
            "--cache-datasets uploads datasets, but the zenodo storage backend is "
            "read-only; pass --remote-storage-backend s3 (or local)"
        )

    import logging as _logging

    if not _logging.getLogger().handlers:
        _logging.basicConfig(
            level=_logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )

    log.enable(args.verbose)
    benchmark_metrics = ["time"] if args.cache_datasets else list(args.metrics)

    # Get repo root (parent of bin directory where this script is)
    repo_root = Path(__file__).parent.parent

    # Load SAPS configuration
    saps_dir = Path(args.saps_dir or ".saps").resolve()
    saps_dir.mkdir(parents=True, exist_ok=True)
    machine_files_dir = saps_dir / "machine_files"
    outputs_dir = saps_dir / "outputs"
    chunk_name = f"chunk-{args.chunk_index}" if args.chunk_count > 1 else None
    if chunk_name:
        machine_files_dir /= chunk_name
        outputs_dir /= chunk_name
    machine_files_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    env_dir = Path(args.env_dir or saps_dir / "results")
    results_dir = Path(args.results_dir or saps_dir / "outputs" / "results")
    if chunk_name:
        env_dir /= chunk_name
        results_dir /= chunk_name

    matrix = saps_config_data.get(
        "matrix",
        {
            "req": {
                "array-api-compat": ["1.14"],
                "numpy": ["2.3"],
                "scipy": ["1.16.2"],
                "sparse": ["0.17.0"],
                "lark": ["1.3.0"],
                "ssgetpy": ["1.0rc2"],
                "networkx": ["3.6"],
            },
            "env_nobuild": {
                "SAPS_FRAMEWORK": [
                    "frameworks/saps_numpy.py",
                    "frameworks/saps_scipy.py",
                    "frameworks/saps_sparse.py",
                ],
                "SAPS_REPO_ROOT": [str(repo_root)],
            },
        },
    )
    matrix_env_nobuild = matrix.setdefault("env_nobuild", {})
    log_path = str(results_dir / "diagnostics.log")
    # Preparing data reads and writes every cached dataset, which only the s3
    # development backend holds; benchmark runs read the published records.
    storage_backend = args.remote_storage_backend or (
        "s3"
        if args.cache_datasets or args.trace_statistics
        else DEFAULT_REMOTE_STORAGE_BACKEND
    )
    storage_bucket = args.remote_storage_bucket or DEFAULT_REMOTE_STORAGE_BUCKET
    cache_dir = str(
        Path(os.environ.get("SAPS_CACHE_DIR") or repo_root / DEFAULT_CACHE_DIR)
        .expanduser()
        .resolve()
    )
    persistent_metadata_path = Path(
        os.environ.get("SAPS_METADATA_PATH", str(repo_root / "metadata.json"))
    )
    persistent_statistics_path = Path(
        os.environ.get("SAPS_STATISTICS_PATH", str(repo_root / "statistics.json"))
    )
    manifest_path = str(
        Path(os.environ.get("SAPS_MANIFEST_PATH") or repo_root / "manifest.json")
        .expanduser()
        .resolve()
    )
    pythonpath = str(repo_root)
    os.environ["PYTHONPATH"] = pythonpath
    saps_env_nobuild = {
        "SAPS_LOG_PATH": log_path,
        "REMOTE_STORAGE_BACKEND": storage_backend,
        "REMOTE_STORAGE_BUCKET": storage_bucket,
        "SAPS_CACHE_DIR": cache_dir,
        "SAPS_MANIFEST_PATH": manifest_path,
        "SAPS_MEASUREMENT_TIMEOUT": str(measurement_timeout or 0),
    }
    if args.memory_limit is not None:
        saps_env_nobuild["SAPS_MEMORY_LIMIT_BYTES"] = str(args.memory_limit)
    if args.cache_datasets:
        saps_env_nobuild["SAPS_CACHE_DATASETS"] = "1"
    else:
        os.environ.pop("SAPS_CACHE_DATASETS", None)

    os.environ.update(saps_env_nobuild)
    for key, value in saps_env_nobuild.items():
        matrix_env_nobuild[key] = [value]
    if args.trace_statistics or args.cache_datasets:
        framework_file = (
            "frameworks/saps_tagger.py"
            if args.trace_statistics
            else "frameworks/saps_numpy.py"
        )
        os.environ["SAPS_FRAMEWORK"] = str(repo_root / framework_file)
        if args.trace_statistics:
            tagger_stats_dir = os.environ.get(
                "SAPS_TAGGER_STATS_DIR", str(outputs_dir / "tagger_stats")
            )
            os.environ["SAPS_TAGGER_STATS_DIR"] = tagger_stats_dir
            os.environ["SAPS_STATISTICS_PATH"] = str(persistent_statistics_path)

    uses_parent_environment = args.trace_statistics or args.cache_datasets

    # Construct ASV config dict with all fields visible
    asv_config_dict = {
        "version": 1,
        "project": "saps",
        "project_url": "https://github.com/SparseArrayProgrammingSuite/SparseArrayProgrammingSuite",
        "repo": str(repo_root),
        "branches": "HEAD",
        "environment_type": (
            "existing:same"
            if uses_parent_environment
            else saps_config_data.get("environment_type", "virtualenv")
        ),
        "install_command": saps_config_data.get(
            "install_command",
            ["in-dir={env_dir} python -mpip install {build_dir}"],
        ),
        "benchmark_dir": str(repo_root / "src/saps/benchmarks"),
        "env_dir": str(env_dir),
        "results_dir": str(results_dir),
        "html_dir": str(outputs_dir / "html"),
        "matrix": matrix,
    }
    for key in ("include", "exclude", "pythons", "install_timeout"):
        if key in saps_config_data:
            asv_config_dict[key] = saps_config_data[key]

    for include in asv_config_dict.get("include", []):
        include_env_nobuild = include.setdefault("env_nobuild", {})
        include_env_nobuild.update(saps_env_nobuild)
    log.info(f"Using SAPS config: {saps_config_data}")
    # Create ASV config from dict
    conf = Config.from_json(asv_config_dict)

    log.info(f"Using SAPS outputs directory: {outputs_dir}")
    log.info(f"Using SAPS dataset cache: {cache_dir}")
    log.info(f"Using SAPS machine files directory: {machine_files_dir}")

    for env_nobuild in [
        conf.matrix.get("env_nobuild", {}),
        *(include.get("env_nobuild", {}) for include in conf.include),
    ]:
        for key in ("SAPS_FRAMEWORK", "SAPS_REPO_ROOT"):
            if key in env_nobuild:
                env_nobuild[key] = _resolve_path_values(env_nobuild[key])

    if asv_config_dict["environment_type"] == "existing:same":
        for key in ("SAPS_FRAMEWORK", "SAPS_REPO_ROOT"):
            values = conf.matrix.get("env_nobuild", {}).get(key)
            if isinstance(values, list) and len(values) == 1:
                os.environ[key] = values[0]

    # Read host details without ASV's interactive, shared machine registry.
    machine_params = Machine()
    machine_params.__dict__.update(Machine.get_defaults())
    machine_params.hostname = machine_params.machine
    if args.machine is not None:
        machine_params.machine = args.machine

    # Normal benchmark runs retain the conventional machine metadata.  Cache
    # and trace workers only need it in memory and may execute concurrently.
    if not uses_parent_environment:
        machine_params.save(str(machine_files_dir))

    if uses_parent_environment:
        environments = [ExistingEnvironment(conf, "same", {}, {})]
    else:
        environments = list(get_environments(conf, None))
        if args.device is not None:
            environments = [
                env
                for env in environments
                if env.env_vars.get("SAPS_DEVICE", "cpu") == args.device
            ]
            if not environments:
                log.warning(f"No framework environments for --device {args.device}")
                return 0
    if not environments:
        raise RuntimeError("No ASV environments available")

    repo = get_repo(conf)
    commit_hash = repo.get_hash_from_name("HEAD")
    commit_date = repo.get_date(commit_hash)
    discovery_environments = [
        ExistingEnvironment(
            conf,
            "same",
            {},
            {("nobuild", "PYTHONPATH"): pythonpath},
        )
    ]
    benchmarks = Benchmarks.discover(
        conf=conf,
        repo=repo,
        environments=discovery_environments,
        commit_hash=[commit_hash],
    )

    results_dir.mkdir(parents=True, exist_ok=True)

    include_tags = {tag.strip() for tag in args.tag if tag and tag.strip()}
    exclude_tags = {
        tag.strip() for tag in args.no_tag if tag and tag.strip()
    } - include_tags
    include_patterns = [re.compile(pattern) for pattern in args.re or []]
    exclude_patterns = [re.compile(pattern) for pattern in args.no_re or []]

    def name_matches(patterns, names) -> bool:
        return any(pattern.search(name) for pattern in patterns for name in names)

    def dataset_predicate(
        benchmark: dict, generator: dict, dataset: dict, _dataset_number: int
    ) -> bool:
        dataset_tags = set(dataset["tags"])
        target_names = (benchmark["name"], generator["name"], dataset["name"])
        positive = (
            not include_tags or not dataset_tags.isdisjoint(include_tags),
            not include_patterns or name_matches(include_patterns, target_names),
        )
        negative = (
            exclude_tags and not dataset_tags.isdisjoint(exclude_tags),
            exclude_patterns and name_matches(exclude_patterns, target_names),
        )
        return all(positive) and not any(negative)

    metadata = _filter_metadata(
        _load_metadata(persistent_metadata_path), dataset_predicate
    )
    if not metadata:
        log.warning(
            f"No datasets match filters: tag={args.tag}, no_tag={args.no_tag}, "
            f"re={args.re}, no_re={args.no_re}"
        )
    trace_had_selected_datasets = bool(metadata)
    if args.trace_statistics:
        statistics = (
            json.loads(persistent_statistics_path.read_text(encoding="utf-8"))
            if persistent_statistics_path.exists()
            else {}
        )
        fresh_statistics = {
            (
                benchmark["name"],
                generator["name"],
                dataset["name"],
                dataset["freshness"],
            )
            for benchmark in statistics.get("benchmarks", [])
            for generator in benchmark.get("generators", [])
            for dataset in generator.get("datasets", [])
            if "freshness" in dataset
        }

        def needs_statistics(
            benchmark: dict, generator: dict, dataset: dict, _dataset_number: int
        ) -> bool:
            return (
                benchmark["name"],
                generator["name"],
                dataset["name"],
                dataset["freshness"],
            ) not in fresh_statistics

        metadata = _filter_metadata(metadata, needs_statistics)

    if args.cache_datasets:
        backend = build_storage_backend(
            storage_backend,
            storage_bucket,
            manifest_path=manifest_path,
            cache_dir=cache_dir,
        )
        manifest_file = Path(manifest_path)
        manifest = (
            json.loads(manifest_file.read_text(encoding="utf-8"))
            if manifest_file.exists()
            else {}
        )
        selected_cache_params = set()

        def needs_caching(
            _benchmark: dict, generator: dict, dataset: dict, _dataset_number: int
        ) -> bool:
            if not generator["cacheable"]:
                return False
            if CACHED_SUITE_TAGS.isdisjoint(dataset["tags"]):
                return False
            manifest_key = dataset["asv_param"]
            record = manifest.get(manifest_key)
            if manifest_key in selected_cache_params:
                return False
            fresh = (
                record is not None
                and all(
                    record.get(key) == dataset[key] for key in ("file", "freshness")
                )
                and "digest" in record
                and backend.manifest_record_exists(manifest_key, record)
            )
            if fresh:
                return False
            selected_cache_params.add(manifest_key)
            return True

        metadata = _filter_metadata(metadata, needs_caching)

    chunk_total = sum(
        len(generator["datasets"])
        for benchmark in metadata
        for generator in benchmark["generators"]
    )
    chunk_kept = chunk_total
    if args.chunk_count > 1:

        def in_chunk(
            _benchmark: dict,
            _generator: dict,
            dataset: dict,
            dataset_number: int,
        ) -> bool:
            if args.cache_datasets:
                # Other upload workers can make entries fresh before we start.
                # Assign by cache key so filtering those entries cannot shift chunks.
                dataset_number = int.from_bytes(
                    hashlib.sha256(dataset["asv_param"].encode()).digest()[:8], "big"
                )
            return dataset_number % args.chunk_count == args.chunk_index

        metadata = _filter_metadata(metadata, in_chunk)
        chunk_kept = sum(
            len(generator["datasets"])
            for benchmark in metadata
            for generator in benchmark["generators"]
        )

    benchmarks = _metadata_to_asv_benchmarks(metadata, benchmarks, benchmark_metrics)
    if args.cache_datasets:
        print(f"Discovered {len(benchmarks)} benchmark entries for caching")
        print(_timeout_message(process_timeout, measurement_timeout))
        failed = _run_asv_benchmarks(
            benchmarks=benchmarks,
            environments=environments,
            machine_params=machine_params,
            commit_hash=commit_hash,
            commit_date=commit_date,
            process_timeout=process_timeout,
            show_stderr=args.show_stderr,
            quick=True,
        )
        print(f"cache summary: selected={chunk_kept} failed_benchmark_entries={failed}")
        return 0 if failed == 0 else 1

    if args.trace_statistics:
        stats_dir = Path(os.environ["SAPS_TAGGER_STATS_DIR"])
        stats_dir.mkdir(parents=True, exist_ok=True)
        for stats_path in stats_dir.glob("*.json"):
            stats_path.unlink()

        print(f"Discovered {len(benchmarks)} benchmark entries for tagger")
        print(_timeout_message(process_timeout, measurement_timeout))
        failed = _run_asv_benchmarks(
            benchmarks=benchmarks,
            environments=environments,
            machine_params=machine_params,
            commit_hash=commit_hash,
            commit_date=commit_date,
            process_timeout=process_timeout,
            show_stderr=args.show_stderr,
            quick=True,
            results_dir=results_dir,
        )
        tagged = sum(1 for _ in stats_dir.glob("*.json"))
        print(f"tag summary: tagged_records={tagged} failed_benchmark_entries={failed}")
        return 0 if failed == 0 and (tagged > 0 or trace_had_selected_datasets) else 1

    print(f"Discovered {len(benchmarks)} benchmark entries")
    print(_timeout_message(process_timeout, measurement_timeout))

    failed = _run_asv_benchmarks(
        benchmarks=benchmarks,
        environments=environments,
        machine_params=machine_params,
        commit_hash=commit_hash,
        commit_date=commit_date,
        process_timeout=process_timeout,
        show_stderr=args.show_stderr,
        quick=args.quick,
        install_project=(conf, repo),
        results_dir=results_dir,
        print_results=True,
        resume=args.resume,
        rounds=args.rounds,
    )
    print(f"benchmark summary: failed_benchmark_entries={failed}")
    # Timing runs measure framework failures as results. Infrastructure errors
    # still propagate; validation, tracing, and caching retain strict exit codes.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
