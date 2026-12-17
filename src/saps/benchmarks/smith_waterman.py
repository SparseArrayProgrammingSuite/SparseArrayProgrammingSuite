import numpy as np

from binsparse.conversions import from_numpy

from saps import licenses
from saps.benchmark import (
    Author,
    Benchmark,
    Contributor,
    DataInstance,
    Dataset,
    Generator,
    License,
    Ref,
)
from saps_framework.binsparse_utils import assert_binsparse_allclose

DNA_ALPHABET = "ACGT"


def encode_dna(sequence: str) -> np.ndarray:
    """Convert a DNA sequence into a NumPy int64 array"""
    return np.array([DNA_ALPHABET.index(c) for c in sequence], dtype=np.int64)


def smith_waterman_reference(a, b, match=3.0, mismatch=-3.0, gap=2.0):
    """Plain Smith-Waterman algorithm implemented with a double for-loop."""
    n, m = len(a), len(b)
    H = np.zeros((n + 1, m + 1), dtype=np.float64)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            score = match if a[i - 1] == b[j - 1] else mismatch
            H[i, j] = max(
                0.0,
                H[i - 1, j - 1] + score,
                H[i - 1, j] - gap,
                H[i, j - 1] - gap,
            )
    return H


def related_dna_pair(
    length: int,
    seed: int,
    substitution_rate: float = 0.1,
    indel_rate: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Two DNA sequences that share a mutated region inside random flanks.

    a is uniformly random. b copies the middle half of a, and applies
    indels (insertions & deletions) and substitutions on a. The algorihtm also pads
    both ends with random letters so that b has a matching length
    (up to the indels). Local alignment should find the shared region.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 4, size=length, dtype=np.int64)
    start, stop = length // 4, length // 4 + length // 2
    core = []
    for letter in a[start:stop]:
        roll = rng.random()
        if roll < indel_rate / 2:
            continue
        if roll < indel_rate:
            core.append(int(rng.integers(0, 4)))
        if rng.random() < substitution_rate:
            letter = (letter + rng.integers(1, 4)) % 4
        core.append(int(letter))
    flank = (length - len(core)) // 2
    left = rng.integers(0, 4, size=max(flank, 0), dtype=np.int64)
    right = rng.integers(
        0, 4, size=max(length - len(core) - flank, 0), dtype=np.int64
    )
    b = np.concatenate([left, np.array(core, dtype=np.int64), right])
    return a, b


class SmithWatermanDataset(Dataset):
    def __init__(
        self,
        name: str,
        pretty_name: str,
        description: str,
        a: np.ndarray,
        b: np.ndarray,
        match: float,
        mismatch: float,
        gap: float,
        expected_max_score: float | None = None,
        suites: list[str] | None = None,
    ):
        self._name = name
        self._pretty_name = pretty_name
        self._description = description
        self._suites = list(suites or [])
        self.a = a
        self.b = b
        self.match = match
        self.mismatch = mismatch
        self.gap = gap
        self.expected_max_score = expected_max_score

    @property
    def name(self) -> str:
        return self._name

    @property
    def pretty_name(self) -> str:
        return self._pretty_name

    @property
    def description(self) -> str:
        return self._description

    @property
    def suites(self) -> list[str]:
        return self._suites

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"


def _smith_waterman_instance(dataset: SmithWatermanDataset) -> DataInstance:
    H = smith_waterman_reference(
        dataset.a,
        dataset.b,
        match=dataset.match,
        mismatch=dataset.mismatch,
        gap=dataset.gap,
    )
    return DataInstance(
        inputs=[
            from_numpy(dataset.a),
            from_numpy(dataset.b),
            from_numpy(np.asarray(dataset.match, dtype=np.float64)),
            from_numpy(np.asarray(dataset.mismatch, dtype=np.float64)),
            from_numpy(np.asarray(dataset.gap, dtype=np.float64)),
        ],
        meta={},
        ref_outputs=[from_numpy(H)],
        ref_meta={"max_score": float(H.max())},
    )


class SmithWatermanTestGenerator(Generator[SmithWatermanDataset]):
    @property
    def name(self) -> str:
        return "smith_waterman_test"

    @property
    def pretty_name(self) -> str:
        return "Smith-Waterman Test"

    @property
    def description(self) -> str:
        return "Small hand-checkable DNA pairs for Smith-Waterman local alignment."

    @property
    def suites(self) -> list[str]:
        return ["test"]

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Akarsh Duddu", "aduddu3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return []

    @property
    def ai_disclosure(self) -> str:
        return (
            "Generative AI might have been used to construct tests. This statement "
            "was written by hand."
        )

    @property
    def notes(self) -> str:
        return (
            "Covers the Wikipedia worked example, identical sequences, sequences "
            "with no matching letters, single letters, unequal lengths, and an "
            "alignment that needs a gap. Scores use Wikipedia's match +3, "
            "mismatch -3 and linear gap penalty of 2."
        )

    @property
    def license(self) -> License | None:
        return licenses.SAPS

    @property
    def cacheable(self) -> bool:
        return False

    @property
    def datasets(self) -> list[SmithWatermanDataset]:
        return [
            SmithWatermanDataset(
                name="wikipedia_example",
                pretty_name="Wikipedia Example",
                description=(
                    "TGTTACGG against GGTTGACTA, which "
                    "was worked in the Wikipedia article."
                ),
                a=encode_dna("TGTTACGG"),
                b=encode_dna("GGTTGACTA"),
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                expected_max_score=13.0,
                suites=["test"],
            ),
            SmithWatermanDataset(
                name="identical",
                pretty_name="Identical",
                description=(
                    "ACGTACGT against itself; where the full string is aligned"
                ),
                a=encode_dna("ACGTACGT"),
                b=encode_dna("ACGTACGT"),
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                expected_max_score=24.0,
                suites=["test"],
            ),
            SmithWatermanDataset(
                name="no_match",
                pretty_name="No Match",
                description="AAAA against CCCC; every score is clamped to zero.",
                a=encode_dna("AAAA"),
                b=encode_dna("CCCC"),
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                expected_max_score=0.0,
                suites=["test"],
            ),
            SmithWatermanDataset(
                name="single_letter",
                pretty_name="Single Letter",
                description="A against A.",
                a=encode_dna("A"),
                b=encode_dna("A"),
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                expected_max_score=3.0,
                suites=["test"],
            ),
            SmithWatermanDataset(
                name="unequal_lengths",
                pretty_name="Unequal Lengths",
                description=(
                    "GATTACA against TACA; the shorter sequence aligns at the end."
                ),
                a=encode_dna("GATTACA"),
                b=encode_dna("TACA"),
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                expected_max_score=12.0,
                suites=["test"],
            ),
            SmithWatermanDataset(
                name="gapped",
                pretty_name="Gapped",
                description=(
                    "ACGTTTACGT against ACGTACGT; the best alignment skips two "
                    "letters."
                ),
                a=encode_dna("ACGTTTACGT"),
                b=encode_dna("ACGTACGT"),
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                expected_max_score=20.0,
                suites=["test"],
            ),
        ]

    def generate(self, dataset: SmithWatermanDataset) -> DataInstance:
        return _smith_waterman_instance(dataset)


class SmithWatermanSyntheticGenerator(Generator[SmithWatermanDataset]):
    @property
    def name(self) -> str:
        return "smith_waterman_synthetic"

    @property
    def pretty_name(self) -> str:
        return "Smith-Waterman Synthetic"

    @property
    def description(self) -> str:
        return (
            "Seeded random DNA pairs that share one mutated region, scored with "
            "Wikipedia's match +3, mismatch -3 and linear gap penalty of 2."
        )

    @property
    def suites(self) -> list[str]:
        return ["standard"]

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Akarsh Duddu", "aduddu3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return []

    @property
    def ai_disclosure(self) -> str:
        return (
            "Generative AI might have been used to construct tests. This statement "
            "was written by hand."
        )

    @property
    def notes(self) -> str:
        return (
            "These lenient scores leave about 99% of the scoring matrix nonzero. "
            "Substitution rate 0.1 and indel rate 0.05."
        )

    @property
    def license(self) -> License | None:
        return licenses.SAPS

    @property
    def datasets(self) -> list[SmithWatermanDataset]:
        a256, b256 = related_dna_pair(256, seed=0)
        a1024, b1024 = related_dna_pair(1024, seed=0)
        a2048, b2048 = related_dna_pair(2048, seed=0)
        return [
            SmithWatermanDataset(
                name="related_dna_256",
                pretty_name="Related Deoxyribonucleic Acid (DNA) 256",
                description="Two 256-letter DNA sequences sharing a mutated region.",
                a=a256,
                b=b256,
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                suites=["standard", "trace"],
            ),
            SmithWatermanDataset(
                name="related_dna_1024",
                pretty_name="Related Deoxyribonucleic Acid (DNA) 1024",
                description="Two 1024-letter DNA sequences sharing a mutated region.",
                a=a1024,
                b=b1024,
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                suites=["standard"],
            ),
            SmithWatermanDataset(
                name="related_dna_2048",
                pretty_name="Related Deoxyribonucleic Acid (DNA) 2048",
                description="Two 2048-letter DNA sequences sharing a mutated region.",
                a=a2048,
                b=b2048,
                match=3.0,
                mismatch=-3.0,
                gap=2.0,
                suites=["standard"],
            ),
        ]

    def generate(self, dataset: SmithWatermanDataset) -> DataInstance:
        return _smith_waterman_instance(dataset)


class SmithWatermanBenchmark(Benchmark):
    @property
    def name(self) -> str:
        return "smith_waterman"

    @property
    def pretty_name(self) -> str:
        return "Smith-Waterman"

    @property
    def description(self) -> str:
        return (
            "Computes the Smith-Waterman local sequence alignment scoring matrix "
            "$H$ of two sequences with a linear gap penalty. Each anti-diagonal "
            "(wavefront) of $H$ depends only on the two before it, so the "
            "dynamic program is expressed as one array step per wavefront. "
            "The match, mismatch and gap scores are inputs; every dataset "
            "uses the values of the Wikipedia "
            "worked example: match +3, mismatch -3 and a linear gap penalty of 2."
        )

    @property
    def suites(self) -> list[str]:
        return ["data-analytics", "iterative-dynamic"]

    @property
    def concepts(self) -> str:
        return """
<ccs2012>
<concept>
<concept_desc>Applied computing~Molecular sequence analysis</concept_desc>
</concept>
<concept>
<concept_desc>Theory of computation~Dynamic programming</concept_desc>
</concept>
</ccs2012>
"""

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Akarsh Duddu", "aduddu3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return [
            Ref(
                title="Identification of common molecular subsequences",
                authors=[
                    Author("Temple F. Smith"),
                    Author("Michael S. Waterman"),
                ],
                journal="Journal of Molecular Biology",
                volume=147,
                number=1,
                pages="195--197",
                year=1981,
                doi="10.1016/0022-2836(81)90087-5",
            ),
        ]

    @property
    def ai_disclosure(self) -> str:
        return (
            "No generative AI was used to write the benchmark function itself. "
            "Generative AI was used to debug code. This statement was written by hand."
        )

    @property
    def notes(self) -> str:
        return (
            "Translated from the dynamic-programming recurrence in "
            "https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm: "
            "H[i, j] = max(0, H[i-1, j-1] + s(a[i-1], b[j-1]), H[i-1, j] - gap, "
            "H[i, j-1] - gap), with H zero on the first row and column. The "
            "benchmark sweeps the anti-diagonals i + j = k for k = 2, ..., n + m, "
            "computing every cell of a wavefront at once. It returns the full "
            "scoring matrix, not the traceback."
        )

    @property
    def correctness(self) -> str:
        return (
            "We check every entry of the scoring matrix H against a plain "
            "double-loop reference. The scores are sums of whole numbers, so "
            "floating-point rounding can't creep in and we require an exact "
            "match. You can fill in the wavefronts in any order and store H in "
            "any format, as long as the final matrix is the same."
        )

    @property
    def generators(self):
        return [SmithWatermanTestGenerator(), SmithWatermanSyntheticGenerator()]

    def benchmark(self, xp, meta: dict, A, B, match, mismatch, gap):
        """Return the scoring matrix H.

        Arrays A and B are 1-D int64 arrays of encoded letters. match,
        mismatch and gap are 0-d float64 arrays; gap is a positive
        cost that is subtracted. meta is empty.
        """
        m, n = A.shape[0], B.shape[0]
        H = xp.zeros((m + 1, n + 1))
        rows = xp.arange(m + 1)
        zero = xp.zeros(1)

        a_rows = xp.take(A, xp.where(rows >= 1, rows - 1, 0))
        prev2 = xp.zeros(m + 1)
        prev1 = xp.zeros(m + 1)
        for k in range(2, m + n + 1):
            lo, hi = max(1, k - n), min(m, k - 1)
            valid = (rows >= lo) & (rows <= hi)
            b_rows = xp.take(B, xp.where(valid, k - 1 - rows, 0))
            score = xp.where(a_rows == b_rows, match, mismatch)
            diag = xp.concat([zero, prev2[:-1]]) + score
            up = xp.concat([zero, prev1[:-1]]) - gap
            left = prev1 - gap
            current = xp.maximum(xp.maximum(diag, up), xp.maximum(left, 0.0))
            current = xp.where(valid, current, 0.0)
            cells = xp.arange(lo, hi + 1)
            H = xp.at(H, (cells, k - cells)).set(current[lo : hi + 1])
            prev2, prev1 = prev1, current
        return H

    def check(self, param):
        super().check(param)
        assert self._ref_outputs is not None, "No reference output"
        assert_binsparse_allclose(
            self._ref_outputs[0], self._output[0], rtol=0.0, atol=0.0
        )
