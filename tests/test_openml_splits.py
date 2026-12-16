from types import SimpleNamespace

import pytest

import numpy as np

from binsparse.conversions import from_numpy, to_numpy

from saps.benchmark import DataInstance
from saps.benchmarks.openml import (
    OpenMLDataset,
    OpenMLDatasetGenerator,
    fetch_openml_train_test_features,
)
from saps.storage import LocalStorageBackend


def dataset(num_train):
    return OpenMLDataset(
        "mnist",
        data_id=554,
        openml_name="mnist_784",
        version=1,
        num_train=num_train,
        scale=255.0,
    )


def fake_openml(monkeypatch, features):
    monkeypatch.setattr(
        "saps.benchmarks.openml._fetch_openml",
        lambda _: SimpleNamespace(data=features, details={"id": "554", "version": "1"}),
    )


def test_openml_datasets_use_standard_60k_10k_split():
    assert {d.name: d.num_train for d in OpenMLDatasetGenerator().datasets} == {
        "mnist": 60000,
        "fashion_mnist": 60000,
    }


def test_openml_downloader_caches_features_and_standard_split(monkeypatch, tmp_path):
    features = np.arange(8, dtype=np.uint8).reshape(4, 2)
    fake_openml(monkeypatch, features)
    generator = OpenMLDatasetGenerator()
    source = dataset(num_train=3)
    backend = LocalStorageBackend(
        tmp_path / "remote", tmp_path / "manifest.json", tmp_path / "cache"
    )
    generator._backend = backend
    assert backend.upload_dataset(generator, source)
    monkeypatch.setattr(
        generator, "generate", lambda _: pytest.fail("Cache not reused")
    )
    prepared = generator.cached_generate(source)

    np.testing.assert_array_equal(
        to_numpy(prepared.inputs[0]), features.astype(np.float32) / 255
    )
    np.testing.assert_array_equal(to_numpy(prepared.inputs[1]), [0, 1, 2])
    np.testing.assert_array_equal(to_numpy(prepared.inputs[2]), [3])
    assert prepared.meta["num_train"] == 3
    assert prepared.meta["num_test"] == 1
    assert prepared.meta["num_rows"] == 4
    assert "num_rows" not in source.metadata


@pytest.mark.parametrize("num_train", [0, 4, 5])
def test_openml_split_needs_train_and_test_rows(monkeypatch, num_train):
    fake_openml(monkeypatch, np.zeros((4, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="too few"):
        OpenMLDatasetGenerator().generate(dataset(num_train))


def test_openml_query_fetch_rejects_legacy_cache(monkeypatch):
    monkeypatch.setattr(
        "saps.benchmarks.openml.fetch_openml_dataset",
        lambda _: DataInstance(
            inputs=[from_numpy(np.zeros((4, 2)))],
            meta={},
        ),
    )
    with pytest.raises(RuntimeError, match="--cache-datasets"):
        fetch_openml_train_test_features("mnist")
