from typing import Any, cast

import numpy as np
import scipy.sparse as sps

from binsparse import BinsparseTensor
from binsparse.conversions import from_numpy, to_numpy, to_scipy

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
from saps.benchmarks.gcn import _SIGMAS, _UNIT_ROUNDOFF, gcn_reference
from saps.benchmarks.ogb import fetch_ogb_nodeprop_dataset, ogb_license
from saps.benchmarks.suitesparse import SuiteSparseDataset, fetch_suitesparse_matrix
from saps.downloaders.ogb import normalized_undirected_adjacency


def _from_binsparse(array):
    try:
        return to_numpy(array)
    except TypeError:
        return to_scipy(array).toarray()


def _gcn_loss(adjacency, features, weights1, bias1, weights2, bias2, targets):
    z1 = adjacency @ features
    h1_pre = z1 @ weights1 + bias1
    h1 = np.maximum(h1_pre, 0)
    z2 = adjacency @ h1
    predictions = z2 @ weights2 + bias2
    diff = predictions - targets
    return np.sum(diff * diff) / predictions.shape[0]


def _loss_and_sigma(adjacency, features, weights1, bias1, weights2, bias2, targets):
    """The exact MSE loss of these weights, and the standard deviation of the
    error float32 rounding adds to computing it (see gcn.gcn_reference)."""
    predictions, sigma = gcn_reference(
        adjacency, features, weights1, bias1, weights2, bias2
    )
    diff = predictions - np.asarray(targets, dtype=np.float64)
    n = predictions.shape[0]
    loss = np.sum(diff * diff) / n
    # Errors in the predictions reach the loss through 2 diff / n, and
    # squaring and summing round diff.size + 2 more times.
    variance = np.sum((2 * diff * sigma / n) ** 2)
    variance += _UNIT_ROUNDOFF**2 * (diff.size + 2) * loss**2
    return float(loss), float(np.sqrt(variance))


def _training_meta(
    adjacency, features, weights1, bias1, weights2, bias2, targets, dataset
) -> dict[str, Any]:
    """Train to the loss that float64 gradient descent reaches in
    dataset.num_iterations steps, in at most twice as many."""
    adjacency = sps.csr_array(adjacency, dtype=np.float64)
    adjacency_t = adjacency.T.tocsr()
    features, weights1, bias1, weights2, bias2, targets = (
        np.asarray(array, dtype=np.float64)
        for array in (features, weights1, bias1, weights2, bias2, targets)
    )
    lr = dataset.learning_rate
    initial = _gcn_loss(adjacency, features, weights1, bias1, weights2, bias2, targets)
    z1 = adjacency @ features
    for _ in range(dataset.num_iterations):
        h1_pre = z1 @ weights1 + bias1
        h1 = np.maximum(h1_pre, 0)
        z2 = adjacency @ h1
        d_y = (2 / targets.shape[0]) * (z2 @ weights2 + bias2 - targets)
        d_h1_pre = (adjacency_t @ (d_y @ weights2.T)) * (h1_pre > 0)
        weights1 = weights1 - lr * (z1.T @ d_h1_pre)
        bias1 = bias1 - lr * np.sum(d_h1_pre, axis=0)
        weights2 = weights2 - lr * (z2.T @ d_y)
        bias2 = bias2 - lr * np.sum(d_y, axis=0)
    final = _gcn_loss(adjacency, features, weights1, bias1, weights2, bias2, targets)
    if not final < initial:
        raise ValueError(
            f"Gradient descent doesn't lower the loss of {dataset.name}: "
            f"{initial} -> {final}"
        )
    return {
        "num_iterations": dataset.num_iterations,
        "max_iter": 2 * dataset.num_iterations,
        "learning_rate": lr,
        # Float32 tracks float64 to about 1e-5 here, so it reaches this
        # slightly looser target at the same step.
        "rel_tol": float(final / initial) * (1 + 1e-3),
    }


def _targets_from_ogb_labels(labels: np.ndarray, num_outputs: int) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.ndim == 1:
        labels = labels.reshape(-1, 1)
    if labels.ndim != 2:
        raise ValueError("OGB labels must be a vector or matrix.")

    if labels.shape[1] == num_outputs:
        return np.nan_to_num(labels.astype(np.float32, copy=False))

    if labels.shape[1] != 1:
        raise ValueError(
            f"Cannot convert OGB labels with shape {labels.shape} to "
            f"{num_outputs} outputs."
        )

    flat_labels = labels[:, 0]
    if num_outputs == 1:
        return np.nan_to_num(flat_labels.astype(np.float32)).reshape(-1, 1)

    targets = np.zeros((labels.shape[0], num_outputs), dtype=np.float32)
    valid = np.isfinite(flat_labels)
    label_ids = flat_labels[valid].astype(np.int64)
    if np.any(label_ids < 0) or np.any(label_ids >= num_outputs):
        raise ValueError("OGB labels contain class IDs outside num_outputs.")
    targets[np.nonzero(valid)[0], label_ids] = 1.0
    return targets


class GCNBackwardDataset(SuiteSparseDataset):
    def __init__(
        self,
        name: str,
        description: str | None = None,
        source_name: str | None = None,
        *,
        feature_dim: int = 1,
        hidden_dim: int = 4,
        out_dim: int = 1,
        num_iterations: int = 10,
        learning_rate: float = 0.01,
        suites: list[str] | None = None,
        pretty_name: str | None = None,
        adjacency: np.ndarray | None = None,
        features: np.ndarray | None = None,
        weights1: np.ndarray | None = None,
        bias1: np.ndarray | None = None,
        weights2: np.ndarray | None = None,
        bias2: np.ndarray | None = None,
        targets: np.ndarray | None = None,
        ref_meta: dict[str, Any] | None = None,
    ):
        super().__init__(
            name,
            source_name=source_name or name,
            pretty_name=pretty_name,
            description=description,
            suites=suites,
        )
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_iterations = num_iterations
        self.learning_rate = learning_rate
        self.adjacency = adjacency
        self.features = features
        self.weights1 = weights1
        self.bias1 = bias1
        self.weights2 = weights2
        self.bias2 = bias2
        self.targets = targets
        self.ref_meta = ref_meta or {}

    @property
    def metadata(self) -> dict[str, Any]:
        data = super().metadata
        data["source_name"] = self.source_name
        data["feature_dim"] = self.feature_dim
        data["hidden_dim"] = self.hidden_dim
        data["out_dim"] = self.out_dim
        data["num_iterations"] = self.num_iterations
        data["learning_rate"] = self.learning_rate
        return data


class GCNBackwardOGBDataset(Dataset):
    """A full-graph GCN training dataset sourced from OGB."""

    def __init__(
        self,
        source_name: str,
        *,
        hidden_dim: int = 64,
        num_iterations: int = 10,
        learning_rate: float = 0.01,
        description: str,
        suites: list[str] | None = None,
    ):
        self.source_name = source_name
        self.hidden_dim = hidden_dim
        self.num_iterations = num_iterations
        self.learning_rate = learning_rate
        self._description = description
        self._suites = suites or []

    @property
    def name(self) -> str:
        return self.source_name

    @property
    def pretty_name(self) -> str:
        return self.source_name

    @property
    def description(self) -> str:
        return self._description

    @property
    def suites(self) -> list[str]:
        return self._suites

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def license(self) -> License | None | Inherit:
        return ogb_license(self.source_name)

    @property
    def metadata(self) -> dict[str, Any]:
        data = super().metadata
        data.update(
            {
                "source_name": self.source_name,
                "hidden_dim": self.hidden_dim,
                "num_iterations": self.num_iterations,
                "learning_rate": self.learning_rate,
            }
        )
        return data


class GCNBackwardTestGenerator(Generator[GCNBackwardDataset]):
    @property
    def name(self) -> str:
        return "gcn_backward_test"

    @property
    def pretty_name(self) -> str:
        return "Graph Convolutional Network (GCN) Backward Test"

    @property
    def description(self) -> str:
        return "Small inlined GCN training examples."

    @property
    def suites(self) -> list[str]:
        return ["test"]

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Tarun Devi", "tdevi3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return GCNBackwardBenchmark().references

    @property
    def ai_disclosure(self) -> str:
        return GCNBackwardBenchmark().ai_disclosure

    @property
    def notes(self) -> str:
        return "Uses small graph examples to verify the GCN training loop."

    @property
    def license(self) -> License | None:
        return licenses.SAPS

    @property
    def cacheable(self) -> bool:
        return False

    @property
    def datasets(self) -> list[GCNBackwardDataset]:
        rng = np.random.default_rng(42)
        degree_train_adj = np.array(
            [
                [0, 1, 1, 1, 1, 0, 0],
                [1, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        degree_targets = degree_train_adj.sum(axis=1, keepdims=True)
        degree_targets = degree_targets / degree_targets.max()
        degree_test_adj = np.array(
            [
                [0, 1, 1, 1, 0, 0],
                [1, 0, 1, 0, 0, 0],
                [1, 1, 0, 0, 1, 0],
                [1, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        degree_test_targets = degree_test_adj.sum(axis=1, keepdims=True)
        degree_test_targets = degree_test_targets / degree_test_targets.max()
        degree_weights1 = rng.standard_normal((1, 4), dtype=np.float32) * 0.5
        degree_weights2 = rng.standard_normal((4, 1), dtype=np.float32) * 0.5
        return [
            GCNBackwardDataset(
                "two_node",
                pretty_name="Two Node",
                suites=["test"],
                adjacency=np.array([[0, 1], [1, 0]], dtype=np.float32),
                features=np.array([[1.0], [2.0]], dtype=np.float32),
                weights1=np.array([[1.0]], dtype=np.float32),
                bias1=np.array([0.0], dtype=np.float32),
                weights2=np.array([[1.0]], dtype=np.float32),
                bias2=np.array([0.0], dtype=np.float32),
                targets=np.array([[2.0], [1.0]], dtype=np.float32),
                num_iterations=10,
                learning_rate=0.01,
                ref_meta={
                    "output_shapes": [(1,), (1, 1), (1,), (1, 1), (1,)],
                },
            ),
            GCNBackwardDataset(
                "multidimensional",
                pretty_name="Multidimensional",
                suites=["test"],
                adjacency=np.array(
                    [
                        [0, 1, 1, 0],
                        [1, 0, 1, 1],
                        [1, 1, 0, 1],
                        [0, 1, 1, 0],
                    ],
                    dtype=np.float32,
                ),
                features=np.array(
                    [
                        [1.0, 0.5],
                        [0.0, 1.0],
                        [1.0, 1.0],
                        [0.5, 0.5],
                    ],
                    dtype=np.float32,
                ),
                weights1=np.array([[0.5, 0.3, 0.1], [0.2, 0.4, 0.6]], dtype=np.float32),
                bias1=np.zeros(3, dtype=np.float32),
                weights2=np.array(
                    [[0.5, 0.5], [0.3, 0.7], [0.2, 0.8]], dtype=np.float32
                ),
                bias2=np.zeros(2, dtype=np.float32),
                targets=np.array(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [1.0, 1.0],
                        [0.5, 0.5],
                    ],
                    dtype=np.float32,
                ),
                num_iterations=100,
                learning_rate=0.01,
                ref_meta={
                    "output_shapes": [(1,), (2, 3), (3,), (3, 2), (2,)],
                },
            ),
            GCNBackwardDataset(
                "degree_loss",
                pretty_name="Degree Loss",
                suites=["test"],
                adjacency=degree_train_adj,
                features=np.ones((7, 1), dtype=np.float32),
                weights1=degree_weights1.copy(),
                bias1=np.zeros(4, dtype=np.float32),
                weights2=degree_weights2.copy(),
                bias2=np.zeros(1, dtype=np.float32),
                targets=degree_targets,
                num_iterations=500,
                learning_rate=0.01,
                ref_meta={
                    "output_shapes": [(1,), (1, 4), (4,), (4, 1), (1,)],
                },
            ),
            GCNBackwardDataset(
                "degree_test_graph_loss",
                pretty_name="Degree Test Graph Loss",
                suites=["test"],
                adjacency=degree_test_adj,
                features=np.ones((6, 1), dtype=np.float32),
                weights1=degree_weights1.copy(),
                bias1=np.zeros(4, dtype=np.float32),
                weights2=degree_weights2.copy(),
                bias2=np.zeros(1, dtype=np.float32),
                targets=degree_test_targets,
                num_iterations=500,
                learning_rate=0.01,
                ref_meta={
                    "output_shapes": [(1,), (1, 4), (4,), (4, 1), (1,)],
                },
            ),
        ]

    def generate(self, dataset: GCNBackwardDataset):
        required = (
            dataset.adjacency,
            dataset.features,
            dataset.weights1,
            dataset.bias1,
            dataset.weights2,
            dataset.bias2,
            dataset.targets,
        )
        if any(item is None for item in required):
            raise ValueError("GCN backward test datasets must define all arrays.")

        ref_meta = dict(dataset.ref_meta)
        adjacency = cast(np.ndarray, dataset.adjacency)
        features = cast(np.ndarray, dataset.features)
        weights1 = cast(np.ndarray, dataset.weights1)
        bias1 = cast(np.ndarray, dataset.bias1)
        weights2 = cast(np.ndarray, dataset.weights2)
        bias2 = cast(np.ndarray, dataset.bias2)
        targets = cast(np.ndarray, dataset.targets)

        return DataInstance(
            inputs=[
                from_numpy(adjacency),
                from_numpy(features),
                from_numpy(weights1),
                from_numpy(bias1),
                from_numpy(weights2),
                from_numpy(bias2),
                from_numpy(targets),
            ],
            meta=_training_meta(
                adjacency,
                features,
                weights1,
                bias1,
                weights2,
                bias2,
                targets,
                dataset,
            ),
            ref_meta=ref_meta,
        )


class GCNBackwardSuiteSparseGenerator(Generator[GCNBackwardDataset]):
    @property
    def name(self) -> str:
        return "gcn_backward_suitesparse"

    @property
    def pretty_name(self) -> str:
        return "Graph Convolutional Network (GCN) Backward SuiteSparse"

    @property
    def description(self) -> str:
        return "Generates random weights for a 2-layer Graph Convolutional Network."

    @property
    def suites(self) -> list[str]:
        return []

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Tarun Devi", "tdevi3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return [
            Ref(
                title="Scorch: A Library for Sparse Deep Learning",
                authors=[
                    Author("Bobby Yan"),
                    Author("Alexander J. Root"),
                    Author("Trevor Gale"),
                    Author("David Broman"),
                    Author("Fredrik Kjolstad"),
                ],
                journal="Arxiv",
                volume="arXiv:2405.16883",
                year=2024,
                url="https://anonymous.4open.science/r/scorch/README.md",
            ),
            Ref(
                title="Open Graph Benchmark: Datasets for Machine Learning on Graphs",
                authors=[
                    Author("Weihua Hu"),
                    Author("Matthias Fey"),
                    Author("Marinka Zitnik"),
                    Author("Yuxiao Dong"),
                    Author("Hongyu Ren"),
                    Author("Bowen Liu"),
                    Author("Michele Catasta"),
                    Author("Jure Leskovec"),
                ],
                journal="Arxiv",
                volume="arXiv:2005.00687",
                year=2020,
                url="https://arxiv.org/abs/2005.00687",
            ),
        ]

    @property
    def ai_disclosure(self) -> str:
        return (
            "No generative AI was used to construct the benchmark function itself."
            " Generative AI might have been used to construct tests. This statement was"
            " written by hand."
        )

    @property
    def notes(self) -> str:
        return (
            "Trains the GCN on SuiteSparse graphs, symmetrized and normalized to "
            r"$D^{-1/2}(A + I)D^{-1/2}$ as in the GCNs of the Open Graph Benchmark "
            "(Hu et al., 2020) and Scorch (Yan et al., 2024); raw matrix values make "
            "gradient descent overflow within a few iterations. The node features, "
            "weights, and targets are standard normal from a fixed seed, and the "
            "biases are zero."
        )

    @property
    def license(self) -> License | None:
        return licenses.SUITESPARSE

    @property
    def datasets(self) -> list[GCNBackwardDataset]:
        return [
            GCNBackwardDataset(
                "Newman/karate",
                "Small social network graph.",
                feature_dim=16,
                hidden_dim=8,
                out_dim=1,
            ),
            GCNBackwardDataset(
                "Newman/dolphins",
                "Medium social network graph.",
                feature_dim=16,
                hidden_dim=8,
                out_dim=1,
            ),
            GCNBackwardDataset(
                "SNAP/ca-GrQc",
                "Larger social network graph.",
                feature_dim=8,
                hidden_dim=16,
                out_dim=1,
            ),
            GCNBackwardDataset(
                "DIMACS10/chesapeake",
                "Small road network graph.",
                feature_dim=8,
                hidden_dim=4,
                out_dim=1,
            ),
            GCNBackwardDataset(
                "Arenas/email",
                "Small molecular graph. - Email network.",
                feature_dim=4,
                hidden_dim=8,
                out_dim=1,
            ),
            GCNBackwardDataset(
                "Muite/Chebyshev3",
                "Medium molecular graph - PDDB protein structure.",
                feature_dim=6,
                hidden_dim=12,
                out_dim=1,
            ),
            GCNBackwardDataset(
                "SNAP/ca-HepPh",
                "Large citation network graph (AIDS-like size).",
                feature_dim=16,
                hidden_dim=32,
                out_dim=1,
            ),
        ]

    @property
    def cacheable(self) -> bool:
        return False

    def generate(self, dataset: GCNBackwardDataset) -> DataInstance:
        problem = self.generate_inputs(dataset)
        # The training target, from a float64 run, is the cached reference.
        reference = GCNBackwardSuiteSparseReferenceGenerator().cached_generate(
            ReferenceDataset(dataset)
        )
        problem.meta.update(reference.meta)
        return problem

    def generate_inputs(self, dataset: GCNBackwardDataset) -> DataInstance:
        feature_dim = dataset.feature_dim
        hidden_dim = dataset.hidden_dim
        out_dim = dataset.out_dim

        raw = fetch_suitesparse_matrix(dataset.source_name)
        coo = to_scipy(raw.inputs[0]).tocoo()
        rng = np.random.default_rng(0)

        # Create feature/weight arrays using the RNG (deterministic)
        n = raw.meta["shape"][0]
        features = rng.standard_normal((n, feature_dim), dtype=np.float32)
        weights1 = rng.standard_normal((feature_dim, hidden_dim), dtype=np.float32)
        bias1 = np.zeros((hidden_dim,), dtype=np.float32)
        weights2 = rng.standard_normal((hidden_dim, out_dim), dtype=np.float32)
        bias2 = np.zeros((out_dim,), dtype=np.float32)
        targets = rng.standard_normal((n, out_dim), dtype=np.float32)

        # Normalize the graph's structure as OGB's GCNs do. Raw matrix values
        # make gradient descent overflow within a few iterations.
        A_bin = normalized_undirected_adjacency(np.stack([coo.row, coo.col]), n)
        features_b = from_numpy(features)
        weights1_b = from_numpy(weights1)
        bias1_b = from_numpy(bias1)
        weights2_b = from_numpy(weights2)
        bias2_b = from_numpy(bias2)
        targets_b = from_numpy(targets)
        return DataInstance(
            inputs=[
                A_bin,
                features_b,
                weights1_b,
                bias1_b,
                weights2_b,
                bias2_b,
                targets_b,
            ],
            meta={},
        )


class GCNBackwardSuiteSparseReferenceGenerator(ReferenceGenerator[GCNBackwardDataset]):
    @property
    def name(self) -> str:
        return "gcn_backward_suitesparse_reference"

    @property
    def pretty_name(self) -> str:
        return "Graph Convolutional Network (GCN) Backward SuiteSparse Reference"

    @property
    def description(self) -> str:
        return (
            "Training targets from a float64 run of Graph Convolutional Network (GCN)"
            " Backward SuiteSparse, cached apart from its inputs."
        )

    @property
    def license(self) -> License | None:
        return GCNBackwardSuiteSparseGenerator().license

    @property
    def datasets(self) -> list[ReferenceDataset[GCNBackwardDataset]]:
        return [
            ReferenceDataset(dataset)
            for dataset in GCNBackwardSuiteSparseGenerator().datasets
        ]

    def generate(self, dataset: ReferenceDataset[GCNBackwardDataset]) -> DataInstance:
        adjacency, *dense = (
            GCNBackwardSuiteSparseGenerator().generate_inputs(dataset.dataset).inputs
        )
        features, weights1, bias1, weights2, bias2, targets = (
            to_numpy(array) for array in dense
        )
        meta = _training_meta(
            to_scipy(adjacency),
            features,
            weights1,
            bias1,
            weights2,
            bias2,
            targets,
            dataset.dataset,
        )
        return DataInstance(inputs=[], meta=meta)


class GCNBackwardSuiteSparseReferenceShellBenchmark(ShellBenchmark):
    @property
    def generator(self) -> Generator:
        return GCNBackwardSuiteSparseReferenceGenerator()


class GCNBackwardOGBGenerator(Generator[GCNBackwardOGBDataset]):
    @property
    def name(self) -> str:
        return "gcn_backward_ogb"

    @property
    def pretty_name(self) -> str:
        return "Graph Convolutional Network (GCN) Backward OGB"

    @property
    def description(self) -> str:
        return "Loads full OGB node-property graphs for 2-layer GCN training."

    @property
    def suites(self) -> list[str]:
        return []

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Tarun Devi", "tdevi3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return GCNBackwardBenchmark().references

    @property
    def ai_disclosure(self) -> str:
        return (
            "No generative AI was used to construct the benchmark function itself. "
            "Generative AI was used to help implement and audit OGB input plumbing, "
            "tests, documentation, and debugging."
        )

    @property
    def notes(self) -> str:
        return (
            "Uses complete real-world node features, graph structure, and labels "
            "from the Open Graph Benchmark for the GCN training loop. SAPS caches "
            "the training target, which takes a float64 run of the training loop "
            "to find, apart from the inputs the OGB shell already caches."
        )

    @property
    def license(self) -> License | None:
        return licenses.OGB_NODEPROP

    @property
    def cacheable(self) -> bool:
        return False

    @property
    def datasets(self) -> list[GCNBackwardOGBDataset]:
        return [
            GCNBackwardOGBDataset(
                "ogbn-arxiv",
                description=(
                    "Citation network of arXiv Computer Science papers for "
                    "node-property prediction."
                ),
                suites=["standard", "trace", "train"],
            ),
            GCNBackwardOGBDataset(
                "ogbn-products",
                description=(
                    "Amazon product co-purchasing network for large-scale "
                    "node-property prediction."
                ),
                # De-listed: ogbn-products is not redistributable (see
                # licenses.OGBN_PRODUCTS).
                suites=[],
            ),
            GCNBackwardOGBDataset(
                "ogbn-proteins",
                description=(
                    "Protein-protein association network with species labels and "
                    "averaged edge-feature node inputs."
                ),
                suites=["standard"],
            ),
        ]

    def generate(self, dataset: GCNBackwardOGBDataset) -> DataInstance:
        problem = self.generate_inputs(dataset)
        # The training target, from a float64 run, is the cached reference.
        reference = GCNBackwardOGBReferenceGenerator().cached_generate(
            ReferenceDataset(dataset)
        )
        problem.meta.update(reference.meta)
        return problem

    def generate_inputs(self, dataset: GCNBackwardOGBDataset) -> DataInstance:
        graph = fetch_ogb_nodeprop_dataset(dataset.source_name)
        feature_dim = graph.num_features
        out_dim = graph.num_outputs
        hidden_dim = dataset.hidden_dim
        targets = _targets_from_ogb_labels(graph.labels, out_dim)

        rng = np.random.default_rng(0)
        weights1 = rng.standard_normal((feature_dim, hidden_dim), dtype=np.float32)
        weights2 = rng.standard_normal((hidden_dim, out_dim), dtype=np.float32)
        bias1 = np.zeros(hidden_dim, dtype=np.float32)
        bias2 = np.zeros(out_dim, dtype=np.float32)
        return DataInstance(
            inputs=[
                graph.adjacency,
                from_numpy(graph.features),
                from_numpy(weights1),
                from_numpy(bias1),
                from_numpy(weights2),
                from_numpy(bias2),
                from_numpy(targets),
            ],
            meta={
                **graph.metadata,
                "num_nodes": graph.num_nodes,
                "num_raw_edges": graph.num_raw_edges,
                "num_features": feature_dim,
                "num_outputs": out_dim,
            },
        )


class GCNBackwardOGBReferenceGenerator(ReferenceGenerator[GCNBackwardOGBDataset]):
    @property
    def name(self) -> str:
        return "gcn_backward_ogb_reference"

    @property
    def pretty_name(self) -> str:
        return "Graph Convolutional Network (GCN) Backward OGB Reference"

    @property
    def description(self) -> str:
        return (
            "Training targets from a float64 run of Graph Convolutional Network (GCN)"
            " Backward OGB, cached apart from its inputs."
        )

    @property
    def license(self) -> License | None:
        return GCNBackwardOGBGenerator().license

    @property
    def datasets(self) -> list[ReferenceDataset[GCNBackwardOGBDataset]]:
        # ogbn-products is de-listed, so its reference isn't cached either.
        return [
            ReferenceDataset(dataset)
            for dataset in GCNBackwardOGBGenerator().datasets
            if dataset.name != "ogbn-products"
        ]

    def generate(
        self, dataset: ReferenceDataset[GCNBackwardOGBDataset]
    ) -> DataInstance:
        adjacency, *dense = (
            GCNBackwardOGBGenerator().generate_inputs(dataset.dataset).inputs
        )
        features, weights1, bias1, weights2, bias2, targets = (
            to_numpy(array) for array in dense
        )
        meta = _training_meta(
            to_scipy(adjacency),
            features,
            weights1,
            bias1,
            weights2,
            bias2,
            targets,
            dataset.dataset,
        )
        return DataInstance(inputs=[], meta=meta)


class GCNBackwardOGBReferenceShellBenchmark(ShellBenchmark):
    @property
    def generator(self) -> Generator:
        return GCNBackwardOGBReferenceGenerator()


class GCNBackwardBenchmark(Benchmark):
    @property
    def name(self) -> str:
        return "gcn_backward"

    @property
    def pretty_name(self) -> str:
        return "Graph Convolutional Network (GCN) Backward"

    @property
    def description(self) -> str:
        return (
            "Trains the same two-layer GCN by gradient descent on a mean squared error "
            "loss, with hand-written derivatives for the backward pass. Each iteration "
            "runs the forward pass, propagates the gradient back through the graph by "
            r"multiplying with $\hat{A}^\top$, masks it by the ReLU, and updates the "
            "weights and biases."
        )

    @property
    def suites(self) -> list[str]:
        return ["machine-learning", "iterative-fixed"]

    @property
    def concepts(self) -> str:
        return """
        <ccs2012>
        <concept>
        <concept_id>10010147.10010257.10010293.10010294</concept_id>
        <concept_desc>Computing methodologies~Neural networks</concept_desc>
        <concept_significance>500</concept_significance>
        </concept>
        <concept>
        <concept_id>10002950.10003624.10003633.10010917</concept_id>
        <concept_desc>Mathematics of computing~Graph algorithms</concept_desc>
        <concept_significance>500</concept_significance>
        </concept>
        </ccs2012>
        """

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Tarun Devi", "tdevi3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return [
            Ref(
                title="Scorch: A Library for Sparse Deep Learning",
                authors=[
                    Author("Bobby Yan"),
                    Author("Alexander J. Root"),
                    Author("Trevor Gale"),
                    Author("David Broman"),
                    Author("Fredrik Kjolstad"),
                ],
                journal="Arxiv",
                volume="arXiv:2405.16883",
                year=2024,
                url="https://anonymous.4open.science/r/scorch/README.md",
            ),
            Ref(
                title="Open Graph Benchmark: Datasets for Machine Learning on Graphs",
                authors=[
                    Author("Weihua Hu"),
                    Author("Matthias Fey"),
                    Author("Marinka Zitnik"),
                    Author("Yuxiao Dong"),
                    Author("Hongyu Ren"),
                    Author("Bowen Liu"),
                    Author("Michele Catasta"),
                    Author("Jure Leskovec"),
                ],
                journal="Arxiv",
                volume="arXiv:2005.00687",
                year=2020,
                url="https://arxiv.org/abs/2005.00687",
            ),
            Ref(
                title=(
                    "Derivation of Back-propagation for Graph Convolutional Networks "
                    "using Matrix Calculus and its Application to Explainable "
                    "Artificial Intelligence"
                ),
                authors=[
                    Author("Yen-Che Hsiao"),
                    Author("Rongting Yue"),
                    Author("Abhishek Dutta"),
                ],
                journal="Arxiv",
                volume="arXiv:2408.01408",
                year=2024,
                url="https://arxiv.org/abs/2408.01408",
            ),
        ]

    @property
    def ai_disclosure(self) -> str:
        return (
            "No generative AI was used to construct the benchmark function itself."
            " Generative AI might have been used to construct tests. This statement was"
            " written by hand."
        )

    @property
    def notes(self) -> str:
        return (
            "Graphs abstract systems of interacting objects, such as social "
            "networks, knowledge graphs, molecules, and biological networks, and "
            "machine learning on graphs is an emerging field (Hu et al., 2020). A "
            "graph is represented by its adjacency matrix A, which is sparse, and "
            "the backward pass multiplies by both A and its transpose A.T. The "
            "backpropagation derivation follows Hsiao et al. (2024).\n"
            "\n"
            "Each iteration:\n"
            "    Forward pass:\n"
            "        Z1 = A @ X\n"
            "        H1_pre = Z1 @ W1 + b1\n"
            "        H1 = ReLU(H1_pre)\n"
            "        Z2 = A @ H1\n"
            "        Y = Z2 @ W2 + b2\n"
            "    Backward pass (MSE loss):\n"
            "        dY = (2/N) * (Y - T)\n"
            "        dW2 = Z2.T @ dY\n"
            "        db2 = sum(dY, axis=0)\n"
            "        dZ2 = dY @ W2.T\n"
            "        dH1 = A.T @ dZ2\n"
            "        dH1_pre = dH1 * (H1_pre > 0)\n"
            "        dW1 = Z1.T @ dH1_pre\n"
            "        db1 = sum(dH1_pre, axis=0)\n"
            "    Weight updates:\n"
            "        W1 = W1 - lr * dW1\n"
            "        b1 = b1 - lr * db1\n"
            "        W2 = W2 - lr * dW2\n"
            "        b2 = b2 - lr * db2"
        )

    @property
    def correctness(self) -> str:
        return (
            "Training stops once the loss falls below a fraction of its initial value, "
            "so we check that the final loss passes the same test, allowing 8 standard "
            r"deviations of float32 rounding error~\cite{higham_new_2019}."
        )

    @property
    def generators(self):
        return [
            GCNBackwardTestGenerator(),
            GCNBackwardSuiteSparseGenerator(),
            GCNBackwardOGBGenerator(),
        ]

    def check(self, param):
        for item in self._output:
            assert isinstance(item, BinsparseTensor), (
                "Output must be in binsparse format"
            )

        outputs = [_from_binsparse(item) for item in self._output]
        output_shapes = (self._ref_meta or {}).get("output_shapes")
        if output_shapes is not None:
            for output, shape in zip(outputs, output_shapes, strict=True):
                assert output.shape == tuple(shape)

        adjacency, *initial, targets = self._input
        try:
            adjacency = to_scipy(adjacency).tocsr()
        except TypeError:
            adjacency = sps.csr_array(to_numpy(adjacency))
        initial = [to_numpy(item) for item in initial]
        targets = to_numpy(targets)
        _, *final = outputs
        initial_loss, initial_sigma = _loss_and_sigma(adjacency, *initial, targets)
        loss, sigma = _loss_and_sigma(adjacency, initial[0], *final, targets)
        assert np.isfinite(loss) and np.isfinite(sigma), "Non-finite loss"
        # Training stops once its rounded loss is below rel_tol times its
        # rounded initial loss; allow _SIGMAS standard deviations of rounding.
        rel_tol = self._meta["rel_tol"]
        limit = rel_tol * (initial_loss + _SIGMAS * initial_sigma) + _SIGMAS * sigma
        assert loss <= limit, (
            f"GCN training loss too high for {param.dataset.name}: {loss} > {limit}"
        )

    """
    Args:
    ----
    xp : array_api
        Array API module (e.g. numpy, cupy, torch)
    adjacency_bench : BinsparseTensor
        Sparse adjacency matrix A (N x N)
    features_bench : BinsparseTensor
        Node feature matrix X (N x F)
    weights1_bench : BinsparseTensor
        Initial weights for first GCN layer W1 (F x H)
    bias1_bench : BinsparseTensor
        Initial bias for first GCN layer b1 (H,)
    weights2_bench : BinsparseTensor
        Initial weights for second GCN layer W2 (H x O)
    bias2_bench : BinsparseTensor
        Initial bias for second GCN layer b2 (O,)
    targets_bench : BinsparseTensor
        Target values T (N x O) for MSE loss
    max_iter : int
        Most gradient descent steps to take
    rel_tol : float
        Stop once the loss is at most rel_tol times the initial loss
    learning_rate : float
        Learning rate for gradient descent

    Returns:
    -------
    tuple
        (final_loss, final_W1, final_b1, final_W2, final_b2)
    """

    def benchmark(
        self,
        xp,
        meta: dict,
        adjacency,
        features,
        weights1,
        bias1,
        weights2,
        bias2,
        targets,
    ):
        adjacency_T = adjacency.T
        max_iter = meta["max_iter"]
        rel_tol = meta["rel_tol"]
        learning_rate = meta["learning_rate"]

        target = None
        for _ in range(max_iter):
            # Forward pass
            Z1 = adjacency @ features  # (N × F)
            H1_pre = Z1 @ weights1 + bias1  # (N × H)
            H1 = xp.maximum(H1_pre, 0)  # (N × H) ReLU
            Z2 = adjacency @ H1  # (N × H)
            Y = Z2 @ weights2 + bias2  # (N × O)

            # MSE loss
            N = Y.shape[0]
            diff = Y - targets
            loss = xp.sum(diff * diff) / N
            if target is None:
                target = rel_tol * loss
            if loss <= target:
                break

            # Backward pass
            dY = (2 / N) * diff

            # Layer 2 gradients
            dW2 = Z2.T @ dY  # (H × O)
            db2 = xp.sum(dY, axis=0)  # (O,)
            dZ2 = dY @ weights2.T  # (N × H)

            # Backprop through adjacency
            dH1 = adjacency_T @ dZ2  # (N × H)

            # Backprop through ReLU
            dH1_pre = dH1 * (H1_pre > 0)  # (N × H)

            # Layer 1 gradients
            dW1 = Z1.T @ dH1_pre  # (F × H)
            db1 = xp.sum(dH1_pre, axis=0)  # (H,)

            weights1 = weights1 - learning_rate * dW1
            bias1 = bias1 - learning_rate * db1
            weights2 = weights2 - learning_rate * dW2
            bias2 = bias2 - learning_rate * db2

        # Compute final outputs
        loss_out = xp.asarray([loss])
        weights1_out = weights1
        bias1_out = bias1
        weights2_out = weights2
        bias2_out = bias2

        return (
            loss_out,
            weights1_out,
            bias1_out,
            weights2_out,
            bias2_out,
        )
