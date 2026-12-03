import math

import numpy as np

from binsparse.conversions import from_numpy, to_numpy
from numba import njit, prange

from saps import licenses
from saps.benchmark import (
    Author,
    Benchmark,
    Contributor,
    DataInstance,
    Dataset,
    Generator,
    Inherit,
    License,
    Ref,
    ReferenceDataset,
    ReferenceGenerator,
    ShellBenchmark,
)
from saps.benchmarks.frostt import (
    fetch_frostt_tensor,
    frostt_tensor_license,
)
from saps.util.tensor_checks import (
    assert_residual,
    decomposition_outputs,
    input_norms,
    stored_entries,
)

# A FROSTT decomposition must reach this fraction of the reference fit. CP-ALS
# explains little of these tensors at the benchmark's rank, so an absolute
# residual tolerance cannot separate a valid result from a degenerate one.
REFERENCE_FIT_RATIO = 0.9


@njit(cache=True, parallel=True)
def _sparse_cp_inner(values, modes, n_modes, weights):
    # Unpack outside prange so workers receive arrays, not nested tuples.
    (i0, f0), (i1, f1), (i2, f2), (i3, f3), (i4, f4) = modes
    inner = 0.0
    for entry in prange(len(values)):
        fitted = 0.0
        for r in range(len(weights)):
            term = weights[r] * f0[i0[entry], r] * f1[i1[entry], r] * f2[i2[entry], r]
            if n_modes > 3:
                term *= f3[i3[entry], r]
            if n_modes > 4:
                term *= f4[i4[entry], r]
            fitted += term
        inner += values[entry] * fitted
    return inner


@njit(cache=True)
def _mode_order(rows, size):
    """Counting-sort stored entries by their index along one mode."""
    pointers = np.zeros(size + 1, dtype=np.int64)
    for entry in range(len(rows)):
        pointers[rows[entry] + 1] += 1
    for row in range(size):
        pointers[row + 1] += pointers[row]
    fill = pointers[:-1].copy()
    order = np.empty(len(rows), dtype=np.int64)
    for entry in range(len(rows)):
        order[fill[rows[entry]]] = entry
        fill[rows[entry]] += 1
    return pointers, order


@njit(cache=True, parallel=True)
def _sparse_mttkrp(values, modes, n_modes, mode, pointers, order, rank):
    (i0, f0), (i1, f1), (i2, f2), (i3, f3), (i4, f4) = modes
    result = np.zeros((len(pointers) - 1, rank))
    # Each worker owns whole output rows, so no two workers write one entry.
    for row in prange(len(pointers) - 1):
        for position in range(pointers[row], pointers[row + 1]):
            entry = order[position]
            for r in range(rank):
                term = 1.0
                if mode != 0:
                    term *= f0[i0[entry], r]
                if mode != 1:
                    term *= f1[i1[entry], r]
                if mode != 2:
                    term *= f2[i2[entry], r]
                if n_modes > 3 and mode != 3:
                    term *= f3[i3[entry], r]
                if n_modes > 4 and mode != 4:
                    term *= f4[i4[entry], r]
                result[row, r] += values[entry] * term
    return result


def _padded_modes(indices, factors):
    modes = tuple(zip(indices, factors, strict=True))
    # Padding aliases an existing mode; inactive modes are never evaluated.
    return modes + (modes[0],) * (5 - len(modes))


def reference_fit(tensor, factors, max_iter, input_norm):
    """Return the fit 1 - ||X - Y||²/||X||² that CP-ALS reaches in float64.

    Runs the benchmark's algorithm from its initial factors, updating modes in
    order with the latest factors, so frameworks can be held to a fraction of it.
    """
    indices, values = stored_entries(tensor)
    factors = [np.asarray(factor, dtype=np.float64) for factor in factors]
    rank = factors[0].shape[1]
    for _ in range(max_iter):
        for mode, size in enumerate(tensor.shape):
            gram = np.prod(
                [f.T @ f for other, f in enumerate(factors) if other != mode], axis=0
            )
            pointers, order = _mode_order(indices[mode], size)
            mttkrp = _sparse_mttkrp(
                values,
                _padded_modes(indices, factors),
                len(factors),
                mode,
                pointers,
                order,
                rank,
            )
            factors[mode] = mttkrp @ np.linalg.pinv(gram)
    if input_norm == 0:
        return 0.0
    model_norm = float(np.sum(np.prod([f.T @ f for f in factors], axis=0)))
    weights = np.ones(rank)
    modes = _padded_modes(indices, factors)
    inner = float(_sparse_cp_inner(values, modes, len(factors), weights))
    return 1 - math.fsum([input_norm, model_norm, -2 * inner]) / input_norm


class CPALSFactorizableDataset(Dataset):
    def __init__(self, name, pretty_name, suites, shape, rank, max_iter=100):
        self._name = name
        self._pretty_name = pretty_name
        self._suites = suites
        self.shape = shape
        self.n = len(shape)
        self.rank = rank
        self.max_iter = max_iter

    @property
    def name(self) -> str:
        return self._name

    @property
    def pretty_name(self) -> str:
        return self._pretty_name

    @property
    def description(self) -> str:
        return f"n = {self.n}, rank = {self.rank}, shape = {self.shape}"

    @property
    def suites(self) -> list[str]:
        return self._suites

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"


class CPALSFactorizableGenerator(Generator[CPALSFactorizableDataset]):
    def __init__(self, n: int | None = None):
        self.n = n

    @property
    def name(self):
        return "cp_als_factorizable"

    @property
    def pretty_name(self):
        return "Canonical Polyadic Alternating Least Squares (CP-ALS) Factorizable"

    @property
    def description(self):
        return """
            Generating small factorizable tensors by creating random factor matrices
            and reconstructing the tensor from them (tensor should decompose easily
            with low reconstruction error).
            """

    @property
    def ai_disclosure(self):
        return (
            "No generative AI was used to construct the benchmark function itself."
            " Generative AI was used to debug some parts of the code. This statement"
            " was written by hand."
        )

    @property
    def notes(self):
        return ""

    @property
    def license(self) -> License | None:
        return licenses.SAPS

    @property
    def references(self):
        return []

    @property
    def suites(self):
        return []

    @property
    def cacheable(self) -> bool:
        return False

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self):
        return [
            Contributor("Grace Wang", "gwang426@gatech.edu"),
        ]

    @property
    def datasets(self):
        datasets = [
            CPALSFactorizableDataset(
                name="tiny_3d",
                pretty_name="Tiny 3D",
                suites=["test"],
                shape=(6, 6, 6),
                rank=2,
                max_iter=20,
            ),
            CPALSFactorizableDataset(
                name="small_3d",
                pretty_name="Small 3D",
                suites=[],
                shape=(20, 20, 20),
                rank=3,
            ),
            CPALSFactorizableDataset(
                name="tiny_4d",
                pretty_name="Tiny 4D",
                suites=["test"],
                shape=(5, 5, 5, 5),
                rank=1,
                max_iter=20,
            ),
            CPALSFactorizableDataset(
                name="small_4d",
                pretty_name="Small 4D",
                suites=[],
                shape=(20, 20, 20, 20),
                rank=4,
            ),
            CPALSFactorizableDataset(
                name="tiny_5d",
                pretty_name="Tiny 5D",
                suites=["test"],
                shape=(4, 4, 4, 4, 4),
                rank=2,
                max_iter=20,
            ),
            CPALSFactorizableDataset(
                name="small_5d",
                pretty_name="Small 5D",
                suites=[],
                shape=(10, 10, 10, 10, 10),
                rank=5,
            ),
        ]

        return [
            dataset for dataset in datasets if self.n is None or dataset.n == self.n
        ]

    def generate(self, dataset: CPALSFactorizableDataset):
        rank = dataset.rank
        rng = np.random.default_rng(42)

        match dataset.n:
            case 3:
                dim1, dim2, dim3 = dataset.shape

                # Create simple factor matrices for easier decomposition
                A = rng.random((dim1, rank)).astype(np.float32)
                B = rng.random((dim2, rank)).astype(np.float32)
                C = rng.random((dim3, rank)).astype(np.float32)

                A = A / np.linalg.norm(A, axis=0, keepdims=True)
                B = B / np.linalg.norm(B, axis=0, keepdims=True)
                C = C / np.linalg.norm(C, axis=0, keepdims=True)
                lambdas = 100 * np.pow(2.0, -np.arange(rank))
                A = A * lambdas

                X = np.einsum("ir,jr,kr->ijk", A, B, C)
                dtype = X.dtype
                initial_A = from_numpy(
                    np.random.default_rng(0).random((dim1, rank)).astype(dtype)
                )
                initial_B = from_numpy(
                    np.random.default_rng(0).random((dim2, rank)).astype(dtype)
                )
                initial_C = from_numpy(
                    np.random.default_rng(0).random((dim3, rank)).astype(dtype)
                )

                X = from_numpy(X)
                max_iter = dataset.max_iter

                return DataInstance(
                    inputs=[X, initial_A, initial_B, initial_C],
                    meta={"n": dataset.n, "rank": rank, "max_iter": max_iter},
                    ref_meta={"rel_error_tol": 0.1},
                )

            case 4:
                dim1, dim2, dim3, dim4 = dataset.shape

                # Create simple factor matrices for easier decomposition
                A = rng.random((dim1, rank)).astype(np.float32)
                B = rng.random((dim2, rank)).astype(np.float32)
                C = rng.random((dim3, rank)).astype(np.float32)
                D = rng.random((dim4, rank)).astype(np.float32)

                A = A / np.linalg.norm(A, axis=0, keepdims=True)
                B = B / np.linalg.norm(B, axis=0, keepdims=True)
                C = C / np.linalg.norm(C, axis=0, keepdims=True)
                D = D / np.linalg.norm(D, axis=0, keepdims=True)
                lambdas = 100 * np.pow(2.0, -np.arange(rank))
                A = A * lambdas

                X = np.einsum("ir,jr,kr,lr->ijkl", A, B, C, D)
                dtype = X.dtype
                initial_A = from_numpy(
                    np.random.default_rng(0).random((dim1, rank)).astype(dtype)
                )
                initial_B = from_numpy(
                    np.random.default_rng(0).random((dim2, rank)).astype(dtype)
                )
                initial_C = from_numpy(
                    np.random.default_rng(0).random((dim3, rank)).astype(dtype)
                )
                initial_D = from_numpy(
                    np.random.default_rng(0).random((dim4, rank)).astype(dtype)
                )

                X = from_numpy(X)
                max_iter = dataset.max_iter

                return DataInstance(
                    inputs=[X, initial_A, initial_B, initial_C, initial_D],
                    meta={"n": dataset.n, "rank": rank, "max_iter": max_iter},
                    ref_meta={"rel_error_tol": 0.1},
                )

            case 5:
                dim1, dim2, dim3, dim4, dim5 = dataset.shape

                # Create simple factor matrices for easier decomposition
                A = rng.random((dim1, rank)).astype(np.float32)
                B = rng.random((dim2, rank)).astype(np.float32)
                C = rng.random((dim3, rank)).astype(np.float32)
                D = rng.random((dim4, rank)).astype(np.float32)
                E = rng.random((dim5, rank)).astype(np.float32)

                A = A / np.linalg.norm(A, axis=0, keepdims=True)
                B = B / np.linalg.norm(B, axis=0, keepdims=True)
                C = C / np.linalg.norm(C, axis=0, keepdims=True)
                D = D / np.linalg.norm(D, axis=0, keepdims=True)
                E = E / np.linalg.norm(E, axis=0, keepdims=True)
                lambdas = 100 * np.pow(2.0, -np.arange(rank))
                A = A * lambdas

                X = np.einsum("ir,jr,kr,lr,mr->ijklm", A, B, C, D, E)
                dtype = X.dtype
                initial_A = from_numpy(
                    np.random.default_rng(0).random((dim1, rank)).astype(dtype)
                )
                initial_B = from_numpy(
                    np.random.default_rng(0).random((dim2, rank)).astype(dtype)
                )
                initial_C = from_numpy(
                    np.random.default_rng(0).random((dim3, rank)).astype(dtype)
                )
                initial_D = from_numpy(
                    np.random.default_rng(0).random((dim4, rank)).astype(dtype)
                )
                initial_E = from_numpy(
                    np.random.default_rng(0).random((dim5, rank)).astype(dtype)
                )

                X = from_numpy(X)
                max_iter = dataset.max_iter

                return DataInstance(
                    inputs=[X, initial_A, initial_B, initial_C, initial_D, initial_E],
                    meta={"n": dataset.n, "rank": rank, "max_iter": max_iter},
                    ref_meta={"rel_error_tol": 0.1},
                )

            case _:
                raise ValueError(f"unsupported CP tensor order {dataset.n}")


class CPALSFROSTTDataset(Dataset):
    def __init__(
        self, name, pretty_name, tensor_name, n, rank, max_iter=20, suites=None
    ):
        self._name = name
        self._pretty_name = pretty_name
        self.tensor_name = tensor_name
        self.n = n
        self.rank = rank
        self.max_iter = max_iter
        self._suites = suites or []

    @property
    def name(self) -> str:
        return self._name

    @property
    def pretty_name(self) -> str:
        return self._pretty_name

    @property
    def description(self) -> str:
        return f"FROSTT tensor {self.tensor_name}, n = {self.n}, rank = {self.rank}."

    @property
    def suites(self) -> list[str]:
        return self._suites

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def license(self) -> License | None | Inherit:
        return frostt_tensor_license(self.tensor_name)


class CPALSFROSTTGenerator(Generator[CPALSFROSTTDataset]):
    def __init__(self, n: int | None = None):
        self.n = n

    @property
    def cacheable(self) -> bool:
        return False

    @property
    def name(self):
        return "cp_als_frostt"

    @property
    def pretty_name(self):
        return "Canonical Polyadic Alternating Least Squares (CP-ALS) FROSTT"

    @property
    def description(self):
        return (
            "Real sparse tensors downloaded from FROSTT (frostt.io), factorized"
            " directly. Sparse residual checks validate the approximation without"
            " constructing the full dense tensor."
        )

    @property
    def suites(self):
        # Only datasets whose tensors are licensed are standard.
        return []

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self):
        return []

    @property
    def references(self):
        return [
            Ref(
                title=(
                    "FROSTT: The Formidable Repository of Open Sparse Tensors and Tools"
                ),
                authors=[
                    Author("Shaden Smith"),
                    Author("Jee W. Choi"),
                    Author("Jiajia Li"),
                    Author("Richard Vuduc"),
                    Author("Jongsoo Park"),
                    Author("Xing Liu"),
                    Author("George Karypis"),
                ],
                url="http://frostt.io/",
                year=2017,
            )
        ]

    @property
    def ai_disclosure(self):
        return (
            "No generative AI was used to write the CP-ALS algorithm itself, which"
            " predates this generator. This generator and its FROSTT data-fetching"
            " were written by a generative AI assistant (Claude) at the user's"
            " direction."
        )

    @property
    def notes(self):
        return (
            "Real sparse tensors from FROSTT exercise CP-ALS's MTTKRP kernel against"
            " genuinely irregular sparsity patterns, unlike the synthetic"
            " low-rank-by-construction tensors generated elsewhere in this file."
        )

    @property
    def license(self) -> License | None:
        return licenses.FROSTT

    @property
    def datasets(self):
        datasets = [
            CPALSFROSTTDataset(
                name=tensor_name,
                pretty_name=tensor_name,
                tensor_name=tensor_name,
                n=n,
                rank=rank,
                max_iter=max_iter,
                suites=suites,
            )
            # Unlicensed tensors are in no cached suite, nor trace or train.
            for n, tensor_name, rank, max_iter, suites in [
                (3, "matmul_2_2_2", 2, 20, ["standard", "trace", "train"]),
                (3, "matmul_3_3_3", 2, 20, ["standard", "trace"]),
                (3, "matmul_4_3_2", 2, 20, ["standard", "trace"]),
                (3, "matmul_4_4_3", 2, 20, ["standard", "trace"]),
                (3, "matmul_4_4_4", 2, 20, ["standard", "trace"]),
                (3, "matmul_5_5_5", 3, 20, ["standard", "trace"]),
                (3, "matmul_6_3_3", 3, 20, ["standard", "trace"]),
                (3, "nell_2", 10, 5, []),
                (3, "vast_2015_mc1_3d", 10, 5, []),
                (3, "nell_1", 10, 5, []),
                (3, "flickr_3d", 10, 5, []),
                (3, "delicious_3d", 10, 5, []),
                (3, "amazon_reviews", 10, 5, []),
                (3, "patents", 10, 5, ["standard"]),
                (3, "reddit_2015", 10, 5, []),
                (3, "fb_m", 10, 5, ["standard"]),
                (3, "darpa", 10, 5, []),
                (4, "toy", 2, 5, []),
                (4, "nips", 10, 5, []),
                (4, "uber_pickups", 10, 5, ["standard", "trace"]),
                (4, "chicago_crime_comm", 10, 5, ["standard", "trace", "train"]),
                (4, "enron", 10, 5, []),
                (4, "flickr_4d", 10, 5, []),
                (4, "delicious_4d", 10, 5, []),
                (5, "lbnl_network", 10, 5, []),
                (5, "chicago_crime_geo", 10, 5, ["standard", "trace", "train"]),
                (5, "vast_2015_mc1_5d", 10, 5, []),
                (5, "lanl2", 10, 5, ["standard"]),
            ]
        ]

        return [
            dataset for dataset in datasets if self.n is None or dataset.n == self.n
        ]

    def generate(self, dataset: CPALSFROSTTDataset):
        problem = self.generate_inputs(dataset)
        reference = CPALSFROSTTReferenceGenerator().cached_generate(
            ReferenceDataset(dataset)
        )
        problem.ref_meta = {**problem.ref_meta, **reference.ref_meta}
        return problem

    def generate_inputs(self, dataset: CPALSFROSTTDataset) -> DataInstance:
        raw = fetch_frostt_tensor(dataset.tensor_name)
        X = raw.inputs[0]
        shape = raw.meta["shape"]
        if dataset.n not in (3, 4, 5) or len(shape) != dataset.n:
            raise ValueError(f"unsupported CP tensor order {dataset.n}")
        rank = dataset.rank
        dtype = np.result_type(X.level.level.values.dtype, np.float32)
        rng = np.random.default_rng(0)
        initial = [rng.random((size, rank)).astype(dtype) for size in shape]
        return DataInstance(
            inputs=[X, *(from_numpy(factor) for factor in initial)],
            meta={"n": dataset.n, "rank": rank, "max_iter": dataset.max_iter},
            ref_meta=raw.ref_meta or input_norms(X),
        )


class CPALSFROSTTReferenceGenerator(ReferenceGenerator[CPALSFROSTTDataset]):
    @property
    def name(self) -> str:
        return "cp_als_frostt_reference"

    @property
    def pretty_name(self) -> str:
        return "Canonical Polyadic Alternating Least Squares (CP-ALS) FROSTT Reference"

    @property
    def description(self) -> str:
        return (
            "Float64 CP-ALS fits for CP-ALS FROSTT, cached apart from its inputs."
        )

    @property
    def license(self) -> License | None:
        return CPALSFROSTTGenerator().license

    @property
    def datasets(self) -> list[ReferenceDataset[CPALSFROSTTDataset]]:
        # Unlicensed tensors are in no suite, so their fits aren't cached either.
        return [
            ReferenceDataset(dataset)
            for dataset in CPALSFROSTTGenerator().datasets
            if dataset.suites
        ]

    def generate(self, dataset: ReferenceDataset[CPALSFROSTTDataset]) -> DataInstance:
        problem = CPALSFROSTTGenerator().generate_inputs(dataset.dataset)
        X, *initial = problem.inputs
        fit = reference_fit(
            X,
            [to_numpy(factor) for factor in initial],
            dataset.dataset.max_iter,
            problem.ref_meta["input_squared_norm"],
        )
        return DataInstance(inputs=[], meta={}, ref_meta={"reference_fit": fit})


class CPALSFROSTTReferenceShellBenchmark(ShellBenchmark):
    @property
    def generator(self) -> Generator:
        return CPALSFROSTTReferenceGenerator()


class CPALSBenchmark(Benchmark):
    """Shared metadata and generators for the dimension-specific benchmarks."""

    n: int

    @property
    def name(self):
        return f"cp_als_{self.n}d"

    @property
    def pretty_name(self):
        return f"Canonical Polyadic Alternating Least Squares (CP-ALS) {self.n}D"

    @property
    def description(self) -> str:
        return (
            "Computes the canonical polyadic (CP) decomposition of an $N$-dimensional "
            "tensor $X$ with alternating least squares (ALS), factoring it into factor "
            r"matrices such that, in 3D, $X_{ijk} \approx \sum_{r} \lambda_r A_{ir} "
            r"B_{jr} C_{kr}$, where $\lambda$ are the weights. Follows the standard "
            "CP-ALS algorithm, repeatedly updating each factor matrix with least "
            "squares fits."
        )

    @property
    def suites(self):
        return ["data-analytics", "numeric-tensor-networks"]

    @property
    def concepts(self) -> str:
        return """
        <ccs2012>
<concept>
<concept_id>10002950.10003705.10011686</concept_id>
<concept_desc>Mathematics of computing~Mathematical software performance</concept_desc>
<concept_significance>500</concept_significance>
</concept>
<concept>
<concept_id>10002950.10003714.10003715</concept_id>
<concept_desc>Mathematics of computing~Numerical analysis</concept_desc>
<concept_significance>500</concept_significance>
</concept>
<concept>
<concept_id>10002950.10003714.10003715</concept_id>
<concept_desc>Mathematics of computing~Numerical analysis</concept_desc>
<concept_significance>500</concept_significance>
</concept>
<concept>
<concept_id>10010147.10010257.10010293.10010309</concept_id>
<concept_desc>Computing methodologies~Factorization methods</concept_desc>
<concept_significance>500</concept_significance>
</concept>
</ccs2012>
"""

    @property
    def authors(self):
        return [Contributor("Grace Wang", "gwang426@gatech.edu")]

    @property
    def references(self):
        return [
            Ref(
                title="Tensor Decompositions and Applications",
                authors=[Author("T. G. Kolda"), Author("B. W. Bader")],
                journal="SIAM Review",
                volume=51,
                number=3,
                pages="455-500",
                year=2009,
                doi="10.1137/07070111X",
            ),
            Ref(
                title="CS 18.335 Final Project: CP Decomposition",
                authors=[Author("Willow Ahrens"), Author("Alvin Shi")],
                url="https://github.com/willow-ahrens/18.335FinalProject/blob/submit/TFGDCANDECOMP.py",
                year=2025,
            ),
            Ref(
                title="Tensorly",
                authors=[
                    Author("Tensorly Contributors"),
                ],
                url="https://github.com/tensorly/tensorly/blob/main/tensorly/decomposition/_cp.py",
                year=2025,
            ),
        ]

    @property
    def ai_disclosure(self):
        return (
            "No generative AI was used to construct the benchmark function itself."
            " Generative AI was used to debug some parts of the code. This statement"
            " was written by hand."
        )

    @property
    def notes(self) -> str:
        return (
            "Computes the CP decomposition using Alternating Least Squares (ALS). "
            r"Factorizes an N-D tensor X into factor matrices such that: $X \approx "
            r"\sum_{r=1}^{R} \lambda_r \cdot a_r \circ b_r \circ ...$ where $\circ$ "
            r"denotes the outer product, R is the rank, and $\lambda$ are the weights. "
            "Handwritten code based on the standard CP-ALS algorithm from Kolda and "
            "Bader (2009). The Alternating Least Squares (ALS) algorithm for "
            "CANDECOMP/PARAFAC (CP) plays a critical role in tensor decomposition, "
            "which has applications in various fields such as signal processing, "
            "pscyhometrics, neuroscience, and graph analysis. Within the ALS "
            "algorithm, the Matricized-Tensor Times Khatri-Rao Product (MTTKRP) "
            "operation is a computationally intensive step that often dominates the "
            "overall runtime. Efficiently implementing MTTKRP is crucial for the "
            "performance of the ALS algorithm. The input tensor is sparse, and the ALS "
            "algorithm takes advantage of this sparsity through its MTTKRP kernel, "
            "which process only the non-zero elements of the tensor. For sparse "
            "tensors with nnz << I * J * K, the complexity reduces from O(I * J * K * "
            "R) to O(nnz * R), where nnz is the number of non-zero elements in the "
            "tensor and R is the decomposition rank. This makes it practical to work "
            "with large-scale applications."
        )

    @property
    def correctness(self) -> str:
        return (
            "Decompositions are not unique, so we check that the reconstruction error "
            r"$\|X - Y\|$ is below a tolerance relative to $\|X\|$, without expanding "
            "the model $Y$, under any floating-point "
            r"reassociation~\cite[(2.6)]{higham_accuracy_1993}. Synthetic tensors "
            "are exactly low rank, so the tolerance is absolute. CP-ALS explains "
            "little of a real FROSTT tensor at the benchmark's rank, so there the "
            r"fit $1 - \|X - Y\|^2 / \|X\|^2$ must reach 90\% of the fit that "
            "float64 CP-ALS reaches from the same initial factors."
        )

    @property
    def generators(self):
        return [
            CPALSFactorizableGenerator(self.n),
            CPALSFROSTTGenerator(self.n),
        ]

    """
    benchmark(X_bench, rank, max_iter)

    Args:
    ----
    xp: The array API module to use
    X_bench: The input sparse tensor in binsparse format
    rank: Number of components (rank) for the decomposition
    max_iter: Maximum number of ALS iterations

    Returns:
    -------
    Tuple of factors plus lambda in binsparse format where:
    - factor matrices are normalized
    - lambda are the component weights
    """

    def check(self, param):
        """Check the Frobenius residual without expanding the model."""
        tensor = self._input[0]
        rank = self._meta["rank"]
        shapes = [(size, rank) for size in tensor.shape] + [(rank,)]
        *factors, weights = decomposition_outputs(self._output, shapes)
        grams = [factor.T @ factor for factor in factors]
        # ||Y||² = w^T (G_1 * ... * G_n) w with factor Grams G_m. Bound the sum
        # of |Y|'s summands with column norms via Cauchy-Schwarz.
        model_norm = float(weights @ np.prod(grams, axis=0) @ weights)
        column_norms = np.prod([np.sqrt(np.diag(gram)) for gram in grams], axis=0)
        model_absolute = float(np.abs(weights) @ column_norms)
        indices, values = stored_entries(tensor)
        modes = _padded_modes(indices, factors)
        inner = float(_sparse_cp_inner(values, modes, len(factors), weights))
        ref_meta = self._ref_meta
        if "reference_fit" in ref_meta:
            # fit >= ratio * reference fit, where fit = 1 - ||X - Y||²/||X||².
            fit = max(ref_meta["reference_fit"], 0.0)
            tolerance = math.sqrt(1 - REFERENCE_FIT_RATIO * fit)
            ref_meta = {**ref_meta, "rel_error_tol": tolerance}
        assert_residual(tensor, ref_meta, model_norm, model_absolute, inner, terms=rank)


class CPALS3DBenchmark(CPALSBenchmark):
    n = 3

    def benchmark(self, xp, meta, X, A, B, C):
        max_iter = meta["max_iter"]

        for _iteration in range(max_iter):
            # Update A
            mttkrp_result = xp.einsum(
                "mttkrp_result[i, r] += X[i, j, k] * B[j, r] * C[k, r]",
                X=X,
                B=B,
                C=C,
            )
            CtC = xp.einsum("CtC[r, s] += C[k, r] * C[k, s]", C=C)
            BtB = xp.einsum("BtB[r, s] += B[j, r] * B[j, s]", B=B)
            G = xp.multiply(CtC, BtB)
            G_pinv = xp.linalg.pinv(G)
            A = xp.matmul(mttkrp_result, G_pinv)

            # Update B
            mttkrp_result = xp.einsum(
                "mttkrp_result[j, r] += X[i, j, k] * A[i, r] * C[k, r]",
                X=X,
                A=A,
                C=C,
            )
            AtA = xp.einsum("AtA[r, s] += A[i, r] * A[i, s]", A=A)
            G = xp.multiply(CtC, AtA)
            G_pinv = xp.linalg.pinv(G)
            B = xp.matmul(mttkrp_result, G_pinv)

            # Update C
            mttkrp_result = xp.einsum(
                "mttkrp_result[k, r] += X[i, j, k] * A[i, r] * B[j, r]",
                X=X,
                A=A,
                B=B,
            )
            BtB = xp.einsum("BtB[r, s] += B[j, r] * B[j, s]", B=B)
            G = xp.multiply(BtB, AtA)
            G_pinv = xp.linalg.pinv(G)
            C = xp.matmul(mttkrp_result, G_pinv)

        # Normalizing factors
        A_norms_sq = xp.einsum("norms[r] += A[i, r] * A[i, r]", A=A)
        B_norms_sq = xp.einsum("norms[r] += B[j, r] * B[j, r]", B=B)
        C_norms_sq = xp.einsum("norms[r] += C[k, r] *C[k, r]", C=C)

        A_norms = xp.sqrt(A_norms_sq)
        B_norms = xp.sqrt(B_norms_sq)
        C_norms = xp.sqrt(C_norms_sq)

        # Computing lambda
        lambda_vals = xp.multiply(xp.multiply(A_norms, B_norms), C_norms)

        A_norms_2d = xp.expand_dims(A_norms, 0)
        B_norms_2d = xp.expand_dims(B_norms, 0)
        C_norms_2d = xp.expand_dims(C_norms, 0)

        # Case: avoiding division by zero
        eps = 1e-10
        A_norms_safe = xp.maximum(A_norms_2d, eps)
        B_norms_safe = xp.maximum(B_norms_2d, eps)
        C_norms_safe = xp.maximum(C_norms_2d, eps)

        A = xp.divide(A, A_norms_safe)
        B = xp.divide(B, B_norms_safe)
        C = xp.divide(C, C_norms_safe)

        return A, B, C, lambda_vals


class CPALS4DBenchmark(CPALSBenchmark):
    n = 4

    def benchmark(self, xp, meta, X, A, B, C, D):
        max_iter = meta["max_iter"]

        for _iteration in range(max_iter):
            # Update A
            mttkrp_result = xp.einsum(
                "mttkrp_result[i, r] += X[i, j, k, l] * B[j, r] * C[k, r] * D[l, r]",
                X=X,
                B=B,
                C=C,
                D=D,
            )
            DtD = xp.einsum("DtD[r, s] += D[l, r] * D[l, s]", D=D)
            CtC = xp.einsum("CtC[r, s] += C[k, r] * C[k, s]", C=C)
            BtB = xp.einsum("BtB[r, s] += B[j, r] * B[j, s]", B=B)

            G = xp.multiply(xp.multiply(DtD, CtC), BtB)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            A = xp.matmul(mttkrp_result, G_pinv)

            # Update B
            mttkrp_result = xp.einsum(
                "mttkrp_result[j, r] += X[i, j, k, l] * A[i, r] * C[k, r] * D[l, r]",
                X=X,
                A=A,
                C=C,
                D=D,
            )
            AtA = xp.einsum("AtA[r, s] += A[i, r] * A[i, s]", A=A)
            G = xp.multiply(xp.multiply(DtD, CtC), AtA)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            B = xp.matmul(mttkrp_result, G_pinv)

            # Update C
            mttkrp_result = xp.einsum(
                "mttkrp_result[k, r] += X[i, j, k, l] * A[i, r] * B[j, r] * D[l, r]",
                X=X,
                A=A,
                B=B,
                D=D,
            )
            BtB = xp.einsum("BtB[r, s] += B[j, r] * B[j, s]", B=B)
            G = xp.multiply(xp.multiply(DtD, BtB), AtA)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            C = xp.matmul(mttkrp_result, G_pinv)

            # Update D
            mttkrp_result = xp.einsum(
                "mttkrp_result[l, r] += X[i, j, k, l] * A[i, r] * B[j, r] * C[k, r]",
                X=X,
                A=A,
                B=B,
                C=C,
            )
            CtC = xp.einsum("CtC[r, s] += C[k, r] * C[k, s]", C=C)
            G = xp.multiply(xp.multiply(CtC, BtB), AtA)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            D = xp.matmul(mttkrp_result, G_pinv)

        # Normalizing factors
        A_norms_sq = xp.einsum("norms[r] += A[i, r] * A[i, r]", A=A)
        B_norms_sq = xp.einsum("norms[r] += B[j, r] * B[j, r]", B=B)
        C_norms_sq = xp.einsum("norms[r] += C[k, r] *C[k, r]", C=C)
        D_norms_sq = xp.einsum("norms[r] += D[l, r] *D[l, r]", D=D)

        A_norms = xp.sqrt(A_norms_sq)
        B_norms = xp.sqrt(B_norms_sq)
        C_norms = xp.sqrt(C_norms_sq)
        D_norms = xp.sqrt(D_norms_sq)

        # Computing lambda
        lambda_vals = xp.multiply(
            xp.multiply(xp.multiply(A_norms, B_norms), C_norms), D_norms
        )

        A_norms_2d = xp.expand_dims(A_norms, 0)
        B_norms_2d = xp.expand_dims(B_norms, 0)
        C_norms_2d = xp.expand_dims(C_norms, 0)
        D_norms_2d = xp.expand_dims(D_norms, 0)

        # Case: avoiding division by zero
        eps = 1e-10
        A_norms_safe = xp.maximum(A_norms_2d, eps)
        B_norms_safe = xp.maximum(B_norms_2d, eps)
        C_norms_safe = xp.maximum(C_norms_2d, eps)
        D_norms_safe = xp.maximum(D_norms_2d, eps)

        A = xp.divide(A, A_norms_safe)
        B = xp.divide(B, B_norms_safe)
        C = xp.divide(C, C_norms_safe)
        D = xp.divide(D, D_norms_safe)

        return A, B, C, D, lambda_vals


class CPALS5DBenchmark(CPALSBenchmark):
    n = 5

    def benchmark(self, xp, meta, X, A, B, C, D, E):
        max_iter = meta["max_iter"]

        for _iteration in range(max_iter):
            # Update A
            mttkrp_result = xp.einsum(
                "mttkrp_result[i, r] += X[i, j, k, l, m] * "
                "B[j, r] * C[k, r] * D[l, r] * E[m, r]",
                X=X,
                B=B,
                C=C,
                D=D,
                E=E,
            )
            EtE = xp.einsum("EtE[r, s] += E[m, r] * E[m, s]", E=E)
            DtD = xp.einsum("DtD[r, s] += D[l, r] * D[l, s]", D=D)
            CtC = xp.einsum("CtC[r, s] += C[k, r] * C[k, s]", C=C)
            BtB = xp.einsum("BtB[r, s] += B[j, r] * B[j, s]", B=B)

            G = xp.multiply(xp.multiply(xp.multiply(EtE, DtD), CtC), BtB)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            A = xp.matmul(mttkrp_result, G_pinv)

            # Update B
            mttkrp_result = xp.einsum(
                "mttkrp_result[j, r] += X[i, j, k, l, m] * "
                "A[i, r] * C[k, r] * D[l, r] * E[m, r]",
                X=X,
                A=A,
                C=C,
                D=D,
                E=E,
            )
            AtA = xp.einsum("AtA[r, s] += A[i, r] * A[i, s]", A=A)
            G = xp.multiply(xp.multiply(xp.multiply(EtE, DtD), CtC), AtA)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            B = xp.matmul(mttkrp_result, G_pinv)

            # Update C
            mttkrp_result = xp.einsum(
                "mttkrp_result[k, r] += X[i, j, k, l, m] * "
                "A[i, r] * B[j, r] * D[l, r] * E[m, r]",
                X=X,
                A=A,
                B=B,
                D=D,
                E=E,
            )
            BtB = xp.einsum("BtB[r, s] += B[j, r] * B[j, s]", B=B)
            G = xp.multiply(xp.multiply(xp.multiply(EtE, DtD), BtB), AtA)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            C = xp.matmul(mttkrp_result, G_pinv)

            # Update D
            mttkrp_result = xp.einsum(
                "mttkrp_result[l, r] += X[i, j, k, l, m] * "
                "A[i, r] * B[j, r] * C[k, r] * E[m, r]",
                X=X,
                A=A,
                B=B,
                C=C,
                E=E,
            )
            CtC = xp.einsum("CtC[r, s] += C[k, r] * C[k, s]", C=C)
            G = xp.multiply(xp.multiply(xp.multiply(EtE, CtC), BtB), AtA)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            D = xp.matmul(mttkrp_result, G_pinv)

            # Update E
            mttkrp_result = xp.einsum(
                "mttkrp_result[m, r] += X[i, j, k, l, m] * "
                "A[i, r] * B[j, r] * C[k, r] * D[l, r]",
                X=X,
                A=A,
                B=B,
                C=C,
                D=D,
            )
            DtD = xp.einsum("DtD[r, s] += D[l, r] * D[l, s]", D=D)
            G = xp.multiply(xp.multiply(xp.multiply(DtD, CtC), BtB), AtA)
            # G = G + xp.eye(rank, dtype=dtype) * epsilon2
            G_pinv = xp.linalg.pinv(G)
            E = xp.matmul(mttkrp_result, G_pinv)

        # Normalizing factors
        A_norms_sq = xp.einsum("norms[r] += A[i, r] * A[i, r]", A=A)
        B_norms_sq = xp.einsum("norms[r] += B[j, r] * B[j, r]", B=B)
        C_norms_sq = xp.einsum("norms[r] += C[k, r] *C[k, r]", C=C)
        D_norms_sq = xp.einsum("norms[r] += D[l, r] *D[l, r]", D=D)
        E_norms_sq = xp.einsum("norms[r] += E[m, r] *E[m, r]", E=E)

        A_norms = xp.sqrt(A_norms_sq)
        B_norms = xp.sqrt(B_norms_sq)
        C_norms = xp.sqrt(C_norms_sq)
        D_norms = xp.sqrt(D_norms_sq)
        E_norms = xp.sqrt(E_norms_sq)

        # Computing lambda
        lambda_vals = xp.multiply(
            xp.multiply(xp.multiply(xp.multiply(A_norms, B_norms), C_norms), D_norms),
            E_norms,
        )

        A_norms_2d = xp.expand_dims(A_norms, 0)
        B_norms_2d = xp.expand_dims(B_norms, 0)
        C_norms_2d = xp.expand_dims(C_norms, 0)
        D_norms_2d = xp.expand_dims(D_norms, 0)
        E_norms_2d = xp.expand_dims(E_norms, 0)

        # Case: avoiding division by zero
        eps = 1e-10
        A_norms_safe = xp.maximum(A_norms_2d, eps)
        B_norms_safe = xp.maximum(B_norms_2d, eps)
        C_norms_safe = xp.maximum(C_norms_2d, eps)
        D_norms_safe = xp.maximum(D_norms_2d, eps)
        E_norms_safe = xp.maximum(E_norms_2d, eps)

        A = xp.divide(A, A_norms_safe)
        B = xp.divide(B, B_norms_safe)
        C = xp.divide(C, C_norms_safe)
        D = xp.divide(D, D_norms_safe)
        E = xp.divide(E, E_norms_safe)

        return A, B, C, D, E, lambda_vals
