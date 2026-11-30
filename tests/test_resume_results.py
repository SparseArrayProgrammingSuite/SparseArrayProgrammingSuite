from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def runner(monkeypatch):
    # main() updates the environment directly; keep its settings local to each test.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    path = Path(__file__).parents[1] / "bin/run_benchmark.py"
    spec = importlib.util.spec_from_file_location("saps_run_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # These tests exercise runner logic, not the installed package versions.
    monkeypatch.setattr(module, "check_generate_environment", lambda: None)
    return module


@pytest.fixture
def setup_resume(runner, tmp_path):
    from asv.runner import BenchmarkResult

    benchmark = {
        "name": "example.time",
        "params": [["a", "b", "c"]],
        "version": "v1",
        "type": "time",
    }
    benchmarks = runner.Benchmarks(
        SimpleNamespace(benchmark_dir=str(tmp_path)), [benchmark]
    )

    def new_results(env_name="test-env"):
        return runner.Results(
            {"machine": "node"}, {}, "123456789abcdef", 0, "3.12", env_name, {}
        )

    def record(results, benchmark, values, selected=None):
        results.add_result(
            benchmark,
            BenchmarkResult(
                values, [None] * len(values), [None] * len(values), 0, "", None
            ),
            selected_idx=selected,
        )

    return benchmark, benchmarks, new_results, record


def test_resume_filters_saved_values_and_preserves_selection(runner, setup_resume):
    benchmark, benchmarks, new_results, record = setup_resume
    results = new_results()
    record(results, benchmark, [0.0, None, None])
    benchmarks._benchmark_selection[benchmark["name"]] = [0, 2]

    filtered = runner._filter_missing_results(benchmarks, results)

    assert filtered.benchmark_selection[benchmark["name"]] == [2]
    assert benchmarks.benchmark_selection[benchmark["name"]] == [0, 2]


def test_resume_matches_reordered_and_new_parameters(runner, setup_resume):
    benchmark, benchmarks, new_results, record = setup_resume
    results = new_results()
    record(results, benchmark, [0.0, float("nan"), None])
    benchmark["params"] = [["c", "a", "d", "b"]]
    benchmarks._benchmark_selection[benchmark["name"]] = [0, 1, 2, 3]

    filtered = runner._filter_missing_results(benchmarks, results)

    assert filtered.benchmark_selection[benchmark["name"]] == [0, 2]


def test_resume_invalidates_changed_benchmark_version(runner, setup_resume):
    benchmark, benchmarks, new_results, record = setup_resume
    results = new_results()
    record(results, benchmark, [1.0, 2.0, 3.0])
    benchmark["version"] = "v2"

    filtered = runner._filter_missing_results(benchmarks, results)

    assert filtered.benchmark_selection[benchmark["name"]] == [0, 1, 2]


@pytest.mark.parametrize("value", [None, 0.0, float("nan")])
def test_resume_filters_unparameterized_benchmarks(runner, setup_resume, value):
    benchmark, benchmarks, new_results, record = setup_resume
    benchmark["params"] = []
    benchmarks._benchmark_selection[benchmark["name"]] = None
    results = new_results()
    record(results, benchmark, [value])

    filtered = runner._filter_missing_results(benchmarks, results)

    assert bool(filtered) == (value is None)


def test_resume_merges_results_per_environment_and_skips_completed_runs(
    runner, setup_resume, monkeypatch, tmp_path
):
    benchmark, benchmarks, new_results, record = setup_resume
    old = new_results()
    record(old, benchmark, [0.0, None, 3.0])
    old.save(tmp_path)
    environments = [
        SimpleNamespace(
            name=name,
            python="3.12",
            env_vars={},
            requirements={},
            install_project=Mock(),
        )
        for name in ("test-env", "other-env")
    ]
    setup = Mock()
    monkeypatch.setattr(runner.Setup, "perform_setup", setup)
    calls = []

    def execute(*, benchmarks, env, results, **kwargs):
        selected = benchmarks.benchmark_selection[benchmark["name"]]
        calls.append((env.name, selected))
        record(results, benchmark, [10.0, 20.0, 30.0], selected)

    monkeypatch.setattr(runner, "run_benchmarks", execute)
    options = {
        "benchmarks": benchmarks,
        "environments": environments,
        "machine_params": SimpleNamespace(machine="node"),
        "commit_hash": old.commit_hash,
        "commit_date": 0,
        "process_timeout": 5,
        "show_stderr": False,
        "quick": True,
        "install_project": (None, None),
        "results_dir": tmp_path,
        "resume": True,
    }

    assert runner._run_asv_benchmarks(**options) == 0
    assert calls == [("test-env", [1]), ("other-env", [0, 1, 2])]
    loaded = new_results()
    loaded.load_data(tmp_path)
    assert loaded.get_result_value(benchmark["name"], benchmark["params"]) == [
        0.0,
        20.0,
        3.0,
    ]

    saved = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
    calls.clear()
    setup.reset_mock()
    for env in environments:
        env.install_project.reset_mock()
    assert runner._run_asv_benchmarks(**options) == 0
    assert calls == []
    setup.assert_not_called()
    for env in environments:
        env.install_project.assert_not_called()
    assert saved == {path: path.read_bytes() for path in tmp_path.rglob("*.json")}


@pytest.mark.parametrize("chunk_index", range(5))
@pytest.mark.parametrize("cache_override", ["", "shared-cache"])
@pytest.mark.parametrize(
    ("timeout_flags", "expected_process", "expected_measurement"),
    [
        ([], 240, "180"),
        (["--process-timeout", "30", "--measurement-timeout", "1"], 30, "1.0"),
    ],
)
def test_competition_selects_standard_simhash_datasets_without_machine_prompts(
    runner,
    monkeypatch,
    tmp_path,
    chunk_index,
    cache_override,
    timeout_flags,
    expected_process,
    expected_measurement,
):
    import json
    import sys

    from saps.benchmarks.simhash_ann import SimHashANNRandomSparseGenerator

    root = Path(runner.__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.setenv("SAPS_CACHE_DIR", cache_override)
    expected_cache = str(root / (cache_override or ".saps/outputs/cache"))
    metadata = json.loads((root / "metadata.json").read_text())["benchmarks"]
    benchmark = next(item for item in metadata if item["name"] == "simhash_ann")
    params = [
        dataset["asv_param"]
        for generator in benchmark["generators"]
        for dataset in generator["datasets"]
    ]
    name = benchmark["asv_ids"]["time"]
    monkeypatch.setattr(
        runner.Benchmarks,
        "discover",
        lambda conf, **kwargs: runner.Benchmarks(
            conf, [{"name": name, "params": [params]}]
        ),
    )

    def get_environments(conf, *args):
        assert conf.matrix["env_nobuild"]["SAPS_CACHE_DIR"] == [expected_cache]
        assert conf.matrix["env_nobuild"]["SAPS_MEASUREMENT_TIMEOUT"] == [
            expected_measurement
        ]
        for include in conf.include:
            assert include["env_nobuild"]["SAPS_CACHE_DIR"] == expected_cache
            assert (
                include["env_nobuild"]["SAPS_MEASUREMENT_TIMEOUT"]
                == expected_measurement
            )
            # ASV runs setup in a temporary working directory.
            with monkeypatch.context() as worker:
                worker.setenv(
                    "SAPS_REPO_ROOT", include["env_nobuild"]["SAPS_REPO_ROOT"]
                )
                worker.chdir(tmp_path)
                for dataset in SimHashANNRandomSparseGenerator().datasets:
                    assert dataset.file == "src/saps/benchmarks/simhash_ann.py"
        return [object()]

    monkeypatch.setattr(runner, "get_environments", get_environments)
    monkeypatch.setattr(
        runner,
        "get_repo",
        lambda conf: SimpleNamespace(
            get_hash_from_name=lambda name: "abcdef123456", get_date=lambda commit: 0
        ),
    )
    machine_load = Mock(side_effect=AssertionError("Must not register a machine"))
    monkeypatch.setattr(runner.Machine, "load", machine_load)
    monkeypatch.setattr(
        runner.Machine, "get_defaults", lambda: {"machine": "host", "cpu": "test"}
    )
    execute = Mock(return_value=0)
    monkeypatch.setattr(runner, "_run_asv_benchmarks", execute)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmark.py",
            *timeout_flags,
            "--config",
            str(root / "competition.config.json"),
            "--re",
            "^simhash_ann$",
            "--saps-dir",
            str(tmp_path),
            "--env-dir",
            str(tmp_path / "env"),
            "--results-dir",
            str(tmp_path / "results"),
            "--machine",
            "run_12345-task-0",
            "--chunk-count",
            "5",
            "--chunk-index",
            str(chunk_index),
        ],
    )

    assert runner.main() == 0
    kwargs = execute.call_args.kwargs
    selected = kwargs["benchmarks"]
    actual = [params[index] for index in selected.benchmark_selection.get(name, [])]
    assert (
        actual
        == [
            "simhash_ann_openml_dense.mnist",
            "simhash_ann_openml_dense.fashion_mnist",
            "simhash_ann_openml_sparse.mnist",
            "simhash_ann_openml_sparse.fashion_mnist",
            "simhash_ann_goodbooks_dense.goodbooks",
            "simhash_ann_goodbooks_sparse.goodbooks",
        ][chunk_index::5]
    )
    assert kwargs["machine_params"].machine == "run_12345-task-0"
    assert kwargs["process_timeout"] == expected_process
    assert kwargs["results_dir"] == tmp_path / "results" / f"chunk-{chunk_index}"
    assert kwargs["resume"] is True
    machine_load.assert_not_called()


def test_saved_diagnostics_preserve_machines_across_resume(
    runner, setup_resume, tmp_path
):
    import json

    benchmark, benchmarks, new_results, record = setup_resume
    name = benchmark["name"]
    results = new_results()
    record(results, benchmark, [1.0, None, float("nan")], [0, 1])
    results.errcode[name] = 1
    results.stderr[name] = "For parameters: b\nfailed setup"
    benchmarks._benchmark_selection[name] = [0, 1]
    runner._save_results(
        results,
        tmp_path,
        benchmarks,
        SimpleNamespace(machine="node", hostname="physical-a", cpu="cpu-a"),
    )
    resumed = new_results()
    resumed.load_data(tmp_path)
    record(resumed, benchmark, [None, 2.0, None], [1])
    benchmarks._benchmark_selection[name] = [1]
    runner._save_results(
        resumed,
        tmp_path,
        benchmarks,
        SimpleNamespace(machine="node", hostname="physical-b", cpu="cpu-b"),
        resume=True,
    )
    (path,) = tmp_path.rglob("*.json")
    document = json.loads(path.read_text())
    first, second = document["saps"]["runs"]
    assert first["errcode"] == 1
    assert first["stderr"] == "For parameters: b\nfailed setup"
    assert first["parameters"] == [["a"], ["b"]]
    assert second["parameters"] == [["b"]]
    assert second["errcode"] == 0
    assert document["saps"]["machines"][first["machine"]]["machine"] == "physical-a"
    assert document["saps"]["machines"][second["machine"]]["machine"] == "physical-b"
    loaded = new_results()
    loaded.load_data(tmp_path)
    assert loaded.get_result_value(name, benchmark["params"])[:2] == [1.0, 2.0]
    assert not list(tmp_path.rglob(".save-*"))


def test_timeout_statuses_are_saved_combined_and_preserved_on_resume(
    runner, setup_resume, tmp_path
):
    import json

    from saps.benchmark_status import STATUS_PREFIX

    benchmark, benchmarks, _, record = setup_resume
    name = benchmark["name"]

    def new_results():
        # Combining results names each framework by its SAPS_FRAMEWORK_NAME.
        return runner.Results(
            {"machine": "node"},
            {},
            "123456789abcdef",
            0,
            "3.12",
            "test-env",
            {"SAPS_FRAMEWORK_NAME": "numpy"},
        )

    results = new_results()
    record(results, benchmark, [None, None, None])
    results.errcode[name] = -256
    results.stderr[name] = "\n".join(
        [
            "For parameters: a",
            "asv: benchmark timed out (timeout 10s)",
            "For parameters: b",
            STATUS_PREFIX
            + json.dumps(
                {
                    "phase": "measurement",
                    "status": "measurement_timeout",
                    "elapsed_seconds": 2,
                    "timeout_seconds": 1,
                }
            ),
            STATUS_PREFIX + json.dumps({"phase": "finished"}),
            "For parameters: c",
            STATUS_PREFIX + json.dumps({"phase": "teardown"}),
            "asv: benchmark timed out (timeout 10s)",
        ]
    )
    expected = ["setup_timeout", "measurement_timeout", "teardown_timeout"]
    statuses = runner.format_results(results, benchmarks)["results"][name][
        "parameter_statuses"
    ]
    assert [r["status"] for r in statuses] == expected
    results_dir = tmp_path / "results"
    runner._save_results(
        results, results_dir, benchmarks, SimpleNamespace(machine="node")
    )
    (path,) = results_dir.rglob("*.json")
    saved = json.loads(path.read_text())
    assert saved["saps"]["runs"][0]["parameter_statuses"] == statuses

    spec = importlib.util.spec_from_file_location(
        "combine_competition_results",
        Path(__file__).parents[1] / "scripts/combine_competition_results.py",
    )
    combiner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(combiner)
    metadata = {
        "benchmarks": [
            {
                "name": "example",
                "asv_ids": {"time": name},
                "generators": [
                    {
                        "name": "generator",
                        "datasets": [
                            {"name": p, "asv_param": p} for p in ("a", "b", "c")
                        ],
                    }
                ],
            }
        ]
    }
    combined, _ = combiner.combine_results(tmp_path, metadata)
    datasets = combined["benchmarks"][0]["generators"][0]["datasets"]
    assert [d["results"][0]["status"] for d in datasets] == expected
    assert datasets[1]["results"][0]["elapsed_seconds"] == 2
    assert datasets[1]["results"][0]["timeout_source"] == "measurement"

    resumed = new_results()
    resumed.load_data(results_dir)
    record(resumed, benchmark, [0.5, None, None], [0])
    benchmarks._benchmark_selection[name] = [0]
    runner._save_results(
        resumed, results_dir, benchmarks, SimpleNamespace(machine="node"), resume=True
    )
    combined, _ = combiner.combine_results(tmp_path, metadata)
    datasets = combined["benchmarks"][0]["generators"][0]["datasets"]
    assert [d["results"][0]["status"] for d in datasets] == ["ok", *expected[1:]]
    saved = json.loads(path.read_text())
    assert [
        r["parameters"] for r in saved["saps"]["runs"][-1]["parameter_statuses"]
    ] == [["a"]]


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], "60"),
        (["--tag", "suite-test"], "60"),
        (["--measurement-timeout", "2"], "2.0"),
        (["--trace-statistics"], "0"),
        (["--cache-datasets"], "0"),
    ],
)
def test_runner_propagates_measurement_timeout(
    runner, tmp_path, monkeypatch, flags, expected
):
    import os
    import sys

    # Stale parent/config settings must not override the runner's limit.
    monkeypatch.setattr(os, "environ", {**os.environ, "SAPS_MEASUREMENT_TIMEOUT": "5"})
    config = {
        "matrix": {"env_nobuild": {"SAPS_MEASUREMENT_TIMEOUT": ["5"]}},
        "include": [
            {"python": "3.12", "env_nobuild": {"SAPS_MEASUREMENT_TIMEOUT": "5"}}
        ],
    }
    monkeypatch.setattr(runner, "_load_saps_config", lambda _: config)
    monkeypatch.setattr(
        sys, "argv", ["run_benchmark.py", "--saps-dir", str(tmp_path), *flags]
    )
    captured = []

    class ConfigCaptured(Exception):
        pass

    def capture(value):
        captured.append(value)
        raise ConfigCaptured

    monkeypatch.setattr(runner.Config, "from_json", capture)
    with pytest.raises(ConfigCaptured):
        runner.main()
    assert os.environ["SAPS_MEASUREMENT_TIMEOUT"] == expected
    assert captured[0]["matrix"]["env_nobuild"]["SAPS_MEASUREMENT_TIMEOUT"] == [
        expected
    ]
    assert (
        captured[0]["include"][0]["env_nobuild"]["SAPS_MEASUREMENT_TIMEOUT"] == expected
    )


def test_upload_chunks_cover_datasets_as_shared_manifest_changes(
    runner, monkeypatch, tmp_path
):
    import json
    import os
    import sys

    monkeypatch.setattr(os, "environ", dict(os.environ))
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setenv("SAPS_MANIFEST_PATH", str(manifest_path))
    monkeypatch.setenv("SAPS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(runner, "_load_saps_config", lambda _: {})
    datasets = [
        {
            "name": f"d{i}",
            "asv_param": f"shared.d{i}",
            "file": "example.py",
            "freshness": "fresh",
            # --cache-datasets prepares only datasets in a cached suite.
            "tags": ["suite-standard"],
        }
        for i in range(64)
    ]
    params = [dataset["asv_param"] for dataset in datasets]
    # Two benchmarks share the same cacheable generator.
    metadata = [
        {
            "name": name,
            "asv_ids": {"time": f"{name}.time"},
            "generators": [{"name": "shared", "cacheable": True, "datasets": datasets}],
        }
        for name in ("first", "second")
    ]
    monkeypatch.setattr(runner, "_load_metadata", lambda _: metadata)
    monkeypatch.setattr(
        runner.Benchmarks,
        "discover",
        lambda conf, **kwargs: runner.Benchmarks(
            conf,
            [{"name": b["asv_ids"]["time"], "params": [params]} for b in metadata],
        ),
    )
    monkeypatch.setattr(
        runner,
        "get_repo",
        lambda conf: SimpleNamespace(
            get_hash_from_name=lambda name: "abcdef123456", get_date=lambda commit: 0
        ),
    )
    monkeypatch.setattr(
        runner,
        "build_storage_backend",
        lambda *args, **kwargs: SimpleNamespace(
            manifest_record_exists=lambda *args: True
        ),
    )
    monkeypatch.setattr(
        runner.Machine, "get_defaults", lambda: {"machine": "host", "cpu": "test"}
    )
    uploaded = []

    def execute(**kwargs):
        manifest = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        )
        for indices in kwargs["benchmarks"].benchmark_selection.values():
            for index in indices:
                key = params[index]
                assert key not in uploaded
                uploaded.append(key)
                manifest[key] = {
                    "file": "example.py",
                    "freshness": "fresh",
                    "digest": key,
                }
        manifest_path.write_text(json.dumps(manifest))
        return 0

    monkeypatch.setattr(runner, "_run_asv_benchmarks", execute)
    # Later tasks see uploads completed by earlier tasks. Chunk ownership must
    # remain fixed despite that shrinking list of datasets needing an upload.
    for chunk in range(8):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_benchmark.py",
                "--cache-datasets",
                "--saps-dir",
                str(tmp_path),
                "--chunk-count",
                "8",
                "--chunk-index",
                str(chunk),
            ],
        )
        assert runner.main() == 0
    assert set(uploaded) == set(params)


@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], ["numpy", "torch"]),
        (["--device", "cpu"], ["numpy"]),
        (["--device", "gpu"], ["torch"]),
    ],
)
@pytest.mark.parametrize(
    "outcome",
    [
        0,
        3,
        RuntimeError("installation failed"),
    ],
)
def test_device_selects_framework_environments(
    runner, monkeypatch, tmp_path, flags, expected, outcome, capsys
):
    import os
    import sys

    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(runner, "_load_saps_config", lambda _: {})
    environments = [
        SimpleNamespace(name="numpy", env_vars={}),
        SimpleNamespace(name="torch", env_vars={"SAPS_DEVICE": "gpu"}),
    ]
    monkeypatch.setattr(runner, "get_environments", lambda conf, _: environments)
    dataset = {"name": "d", "asv_param": "g.d", "file": "x.py", "tags": []}
    metadata = [
        {
            "name": "b",
            "asv_ids": {"time": "b.time"},
            "generators": [{"name": "g", "cacheable": False, "datasets": [dataset]}],
        }
    ]
    monkeypatch.setattr(runner, "_load_metadata", lambda _: metadata)
    monkeypatch.setattr(
        runner.Benchmarks,
        "discover",
        lambda conf, **kwargs: runner.Benchmarks(
            conf, [{"name": "b.time", "params": [["g.d"]]}]
        ),
    )
    monkeypatch.setattr(
        runner,
        "get_repo",
        lambda conf: SimpleNamespace(
            get_hash_from_name=lambda name: "abcdef123456", get_date=lambda commit: 0
        ),
    )
    monkeypatch.setattr(
        runner.Machine, "get_defaults", lambda: {"machine": "host", "cpu": "test"}
    )
    selected = []

    def execute(**kwargs):
        selected.extend(env.name for env in kwargs["environments"])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(runner, "_run_asv_benchmarks", execute)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_benchmark.py",
            "--saps-dir",
            str(tmp_path),
            *flags,
        ],
    )
    if isinstance(outcome, Exception):
        with pytest.raises(RuntimeError, match="installation failed"):
            runner.main()
    else:
        assert runner.main() == 0
        assert f"failed_benchmark_entries={outcome}" in capsys.readouterr().out
    assert selected == expected


def test_device_without_matching_environments_succeeds(runner, monkeypatch, tmp_path):
    import os
    import sys

    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setattr(runner, "_load_saps_config", lambda _: {})
    monkeypatch.setattr(
        runner,
        "get_environments",
        lambda conf, _: [SimpleNamespace(name="numpy", env_vars={})],
    )
    monkeypatch.setattr(
        runner.Machine, "get_defaults", lambda: {"machine": "host", "cpu": "test"}
    )
    run = Mock()
    monkeypatch.setattr(runner, "_run_asv_benchmarks", run)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_benchmark.py", "--saps-dir", str(tmp_path), "--device", "gpu"],
    )
    assert runner.main() == 0
    run.assert_not_called()
