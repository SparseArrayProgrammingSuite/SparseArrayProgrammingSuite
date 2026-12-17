import pytest

import numpy as np

from binsparse.conversions import from_numpy, to_numpy

from frameworks.saps_numpy import NumpyFramework
from frameworks.saps_smart import SmartSparseFramework
from saps.benchmark import Param
from saps.benchmarks.smith_waterman import (
    SmithWatermanBenchmark,
    SmithWatermanSyntheticGenerator,
    SmithWatermanTestGenerator,
    encode_dna,
    related_dna_pair,
    smith_waterman_reference,
)
from saps_framework.binsparse_utils import assert_binsparse_allclose

_TEST_DATASETS = SmithWatermanTestGenerator().datasets


def test_reference_wikipedia_example():
    H = smith_waterman_reference("TGTTACGG", "GGTTGACTA")
    assert H.shape == (9, 10)
    assert H.max() == 13.0
    assert H[6, 7] == 13.0


def test_reference_hand_checked_matrix():
    H = smith_waterman_reference("AC", "AAC")
    expected = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 3.0, 1.0],
            [0.0, 1.0, 1.0, 6.0],
        ]
    )
    np.testing.assert_array_equal(H, expected)


def test_reference_no_match_is_all_zero():
    H = smith_waterman_reference("AAAA", "CCCC")
    np.testing.assert_array_equal(H, np.zeros((5, 5)))


def test_reference_identical_is_diagonal():
    H = smith_waterman_reference("ACGT", "ACGT")
    np.testing.assert_array_equal(np.diag(H), [0.0, 3.0, 6.0, 9.0, 12.0])


def test_reference_accepts_encoded_sequences():
    np.testing.assert_array_equal(
        smith_waterman_reference(encode_dna("GATTACA"), encode_dna("TACA")),
        smith_waterman_reference("GATTACA", "TACA"),
    )


def test_related_dna_pair_is_deterministic():
    a0, b0 = related_dna_pair(128, seed=0)
    a1, b1 = related_dna_pair(128, seed=0)
    np.testing.assert_array_equal(a0, a1)
    np.testing.assert_array_equal(b0, b1)
    assert a0.dtype == b0.dtype == np.dtype(np.int64)
    assert set(np.unique(np.concatenate([a0, b0]))) <= {0, 1, 2, 3}


def test_related_dna_pair_shares_a_region():
    a, b = related_dna_pair(128, seed=0)
    related = smith_waterman_reference(a, b).max()
    rng = np.random.default_rng(1)
    random_b = rng.integers(0, 4, size=len(b))
    unrelated = smith_waterman_reference(a, random_b).max()
    assert related > 2 * unrelated


@pytest.mark.parametrize("dataset", _TEST_DATASETS, ids=lambda d: d.name)
def test_generated_reference(dataset):
    problem = SmithWatermanTestGenerator().generate(dataset)
    a, b, match, mismatch, gap = (to_numpy(x) for x in problem.inputs)
    H = to_numpy(problem.ref_outputs[0])
    assert a.dtype == b.dtype == np.dtype(np.int64)
    assert H.shape == (len(a) + 1, len(b) + 1)
    np.testing.assert_array_equal(H[0, :], 0.0)
    np.testing.assert_array_equal(H[:, 0], 0.0)
    assert match.shape == mismatch.shape == gap.shape == ()
    assert match.dtype == mismatch.dtype == gap.dtype == np.dtype(np.float64)
    assert (match, mismatch, gap) == (dataset.match, dataset.mismatch, dataset.gap)
    assert problem.meta == {}
    assert problem.ref_meta == {"max_score": H.max()}
    if dataset.expected_max_score is not None:
        assert H.max() == dataset.expected_max_score


def test_synthetic_datasets_have_requested_lengths():
    for dataset in SmithWatermanSyntheticGenerator().datasets:
        length = int(dataset.name.rsplit("_", 1)[1])
        assert len(dataset.a) == length
        assert abs(len(dataset.b) - length) <= 1


def _setup(dataset):
    benchmark = SmithWatermanBenchmark()
    param = Param(SmithWatermanTestGenerator(), dataset)
    benchmark.setup(param, xp=NumpyFramework(), use_cache=False)
    return benchmark, param


@pytest.mark.parametrize("dataset", _TEST_DATASETS, ids=lambda d: d.name)
def test_checker_accepts_reference(dataset):
    benchmark, param = _setup(dataset)
    benchmark._output = [benchmark._ref_outputs[0]]
    benchmark.check(param)
    del benchmark._output
    benchmark.teardown(param)


def test_checker_rejects_off_by_one():
    benchmark, param = _setup(_TEST_DATASETS[0])
    H = to_numpy(benchmark._ref_outputs[0]).copy()
    H[-1, -1] += 1.0
    benchmark._output = [from_numpy(H)]
    with pytest.raises(AssertionError):
        benchmark.check(param)

    benchmark._ref_outputs = None
    with pytest.raises(AssertionError, match="No reference output"):
        benchmark.check(param)
    del benchmark._output
    benchmark.teardown(param)


def test_checker_rejects_wrong_shape():
    benchmark, param = _setup(_TEST_DATASETS[0])
    H = to_numpy(benchmark._ref_outputs[0])
    benchmark._output = [from_numpy(H[1:, 1:].copy())]
    with pytest.raises(AssertionError, match="shape"):
        benchmark.check(param)
    del benchmark._output
    benchmark.teardown(param)


@pytest.mark.parametrize("framework_cls", [NumpyFramework, SmartSparseFramework])
@pytest.mark.parametrize("dataset", _TEST_DATASETS, ids=lambda d: d.name)
def test_benchmark_matches_reference(dataset, framework_cls):
    xp = framework_cls()
    A = xp.from_binsparse(from_numpy(dataset.a))
    B = xp.from_binsparse(from_numpy(dataset.b))
    match, mismatch, gap = (
        xp.from_binsparse(from_numpy(np.asarray(score, dtype=np.float64)))
        for score in (dataset.match, dataset.mismatch, dataset.gap)
    )
    H = SmithWatermanBenchmark().benchmark(xp, {}, A, B, match, mismatch, gap)
    expected = smith_waterman_reference(
        dataset.a,
        dataset.b,
        match=dataset.match,
        mismatch=dataset.mismatch,
        gap=dataset.gap,
    )
    assert_binsparse_allclose(
        from_numpy(expected), xp.to_binsparse(H), rtol=0.0, atol=0.0
    )
