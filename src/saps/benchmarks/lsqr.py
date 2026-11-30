from typing import Any

import numpy as np
import scipy.sparse as scipy_sparse

import sparse as pydata_sparse
from binsparse import BinsparseTensor
from binsparse.conversions import from_numpy, from_scipy, to_numpy, to_scipy, to_sparse

from saps import licenses
from saps.benchmark import (
    Author,
    Benchmark,
    Contributor,
    DataInstance,
    Generator,
    License,
    Ref,
)
from saps.benchmarks.suitesparse import (
    SuiteSparseDataset,
    fetch_suitesparse_linear_system,
)
from saps.util.error_bounds import operation_error_bound, summation_error_bound


class LSQRDataset(SuiteSparseDataset):
    def __init__(
        self,
        source_name: str,
        *,
        pretty_name: str | None = None,
        noise_amt: float = 0.1,
        suites: list[str] | None = None,
        A: np.ndarray | None = None,
        b: np.ndarray | None = None,
        convergence: str | None = None,
        rhs_index: int | None = None,
        max_iter: int = 1000,
        rel_tol: float = 1e-6,
    ):
        name = source_name
        if rhs_index is not None:
            name = f"{source_name}_rhs{rhs_index}"
            pretty_name = f"{source_name} (Right-Hand Side (RHS) {rhs_index})"
        super().__init__(
            name,
            source_name=source_name,
            pretty_name=pretty_name,
            suites=suites,
            rhs_index=rhs_index,
        )
        self.noise_amt = noise_amt
        self.A = A
        self.b = b
        self.convergence = convergence
        self.max_iter = max_iter
        self.rel_tol = rel_tol

    def benchmark_meta(self) -> dict[str, Any]:
        return {"max_iter": self.max_iter, "rel_tol": self.rel_tol}

    @property
    def metadata(self) -> dict[str, Any]:
        data = super().metadata
        data["noise_amt"] = self.noise_amt
        return data


class LSQRTestGenerator(Generator[LSQRDataset]):
    @property
    def name(self) -> str:
        return "lsqr_test"

    @property
    def pretty_name(self) -> str:
        return "Least Squares (LSQR) Test"

    @property
    def description(self) -> str:
        return "Inlined matrices from the LSQR pytest examples."

    @property
    def suites(self) -> list[str]:
        return ["test"]

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Benjamin Berol", "bberol3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return LSQRBenchmark().references

    @property
    def ai_disclosure(self) -> str:
        return LSQRBenchmark().ai_disclosure

    @property
    def notes(self) -> str:
        return "Uses small inlined least-squares systems to verify convergence."

    @property
    def license(self) -> License | None:
        return licenses.SAPS

    @property
    def cacheable(self) -> bool:
        return False

    @property
    def datasets(self) -> list[LSQRDataset]:
        return [
            LSQRDataset(
                "underdetermined_3",
                pretty_name="Underdetermined 3",
                suites=["test"],
                A=np.array([[6.0, -1.0, 0.0], [-1.0, 6.0, -1.0]]),
                b=np.array([4.1, 10.1]),
                convergence="residual",
            ),
            LSQRDataset(
                "overdetermined_3",
                pretty_name="Overdetermined 3",
                suites=["test"],
                A=np.array(
                    [
                        [7.0, 2.0, 1.0],
                        [2.0, 6.0, -1.0],
                        [1.0, -1.0, 5.0],
                        [4.0, -3.0, 1.0],
                    ]
                ),
                b=np.array([13.2, -3.3, 8.1, 12.4]),
                convergence="gradient",
            ),
            LSQRDataset(
                "exact_3",
                pretty_name="Exact 3",
                suites=["test"],
                A=np.array([[6.0, -1.0, 0.0], [-1.0, 6.0, -1.0], [0.0, -1.0, 6.0]]),
                b=np.array([4.0, 8.0, 16.0]),
                convergence="residual",
            ),
            LSQRDataset(
                "underdetermined_4",
                pretty_name="Underdetermined 4",
                suites=["test"],
                A=np.array(
                    [
                        [8.0, -1.0, 0.0, 0.0],
                        [-1.0, 8.0, -1.0, 0.0],
                        [0.0, -1.0, 8.0, -1.0],
                    ]
                ),
                b=np.array([8.1, -2.2, 6.3]),
                convergence="residual",
            ),
            LSQRDataset(
                "overdetermined_sparse",
                pretty_name="Overdetermined Sparse",
                suites=["test"],
                A=np.array(
                    [
                        [12.0, 2.0, -1.0],
                        [2.0, 10.0, 3.0],
                        [-1.0, 3.0, 9.0],
                        [5.0, 1.0, 2.0],
                    ]
                ),
                b=np.array([40.1, 10.2, -18.3, 15.4]),
                convergence="gradient",
            ),
            LSQRDataset(
                "exact_4",
                pretty_name="Exact 4",
                suites=["test"],
                A=np.array(
                    [
                        [8.0, -1.0, 0.0, 0.0],
                        [-1.0, 8.0, -1.0, 0.0],
                        [0.0, -1.0, 8.0, -1.0],
                        [0.0, 0.0, -1.0, 8.0],
                    ]
                ),
                b=np.array([8.0, -2.0, 6.0, 15.0]),
                convergence="residual",
            ),
            LSQRDataset(
                "scaled_underdetermined",
                pretty_name="Scaled Underdetermined",
                suites=["test"],
                A=np.array([[120.0, -2.0, 0.0], [-2.0, 120.0, -2.0]]),
                b=np.array([118.1, 116.1]),
                convergence="residual",
            ),
            LSQRDataset(
                "overdetermined_dense",
                pretty_name="Overdetermined Dense",
                suites=["test"],
                A=np.array(
                    [[1.0, 2.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 4.0], [2.0, 1.0, 3.0]]
                ),
                b=np.array([5.1, 7.2, 11.3, 12.4]),
                convergence="gradient",
            ),
            LSQRDataset(
                "exact_5",
                pretty_name="Exact 5",
                suites=["test"],
                A=np.array(
                    [
                        [15.0, -2.0, 0.0, 0.0, -1.0],
                        [-2.0, 14.0, -3.0, 0.0, 0.0],
                        [0.0, -3.0, 16.0, -2.0, 0.0],
                        [0.0, 0.0, -2.0, 15.0, -3.0],
                        [-1.0, 0.0, 0.0, -3.0, 17.0],
                    ]
                ),
                b=np.array([27.0, -1.0, -18.0, 8.0, 46.0]),
                convergence="residual",
            ),
        ]

    def generate(self, dataset: LSQRDataset) -> DataInstance:
        if dataset.A is None or dataset.b is None or dataset.convergence is None:
            raise ValueError("LSQR test datasets must define A, b, and convergence.")
        return DataInstance(
            inputs=[
                from_numpy(dataset.A),
                from_numpy(dataset.b),
            ],
            meta=dataset.benchmark_meta(),
            ref_outputs=[from_scipy(scipy_sparse.coo_array(np.abs(dataset.A)))],
            ref_meta={
                "convergence": dataset.convergence,
                "bnorm": float(np.linalg.norm(dataset.b)),
                "gradient_scale": float(np.linalg.norm(dataset.A.T @ dataset.b)),
            },
        )


class LSQRSuiteSparseGenerator(Generator[LSQRDataset]):
    @property
    def name(self) -> str:
        return "lsqr_suitesparse"

    @property
    def pretty_name(self) -> str:
        return "Least Squares (LSQR) SuiteSparse"

    @property
    def description(self) -> str:
        return (
            "Data collected from SuiteSparse Matrix Collection consisting of "
            "square and rectangular matrices. Following the methodology of "
            "Paige and Saunders the problems span a range of convergence "
            "criteria from well-conditioned to extremely ill-conditioned."
        )

    @property
    def suites(self) -> list[str]:
        return []

    @property
    def concepts(self) -> str:
        return "<ccs2012></ccs2012>"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Benjamin Berol", "bberol3@gatech.edu")]

    @property
    def references(self) -> list[Ref]:
        return LSQRBenchmark().references

    @property
    def ai_disclosure(self) -> str:
        return LSQRBenchmark().ai_disclosure

    @property
    def notes(self) -> str:
        return self.description

    @property
    def license(self) -> License | None:
        return licenses.SUITESPARSE

    @property
    def cacheable(self) -> bool:
        return False

    @property
    def datasets(self) -> list[LSQRDataset]:
        return [
            LSQRDataset(
                "ANSYS/Delor338K",
                suites=["standard"],
                max_iter=1000,
                rel_tol=1e-06,
            ),
            LSQRDataset(
                "HB/ash219", suites=["standard", "trace"], max_iter=1000, rel_tol=1e-06
            ),
            LSQRDataset(
                "HB/ash331", suites=["standard", "trace"], max_iter=1000, rel_tol=1e-06
            ),
            LSQRDataset(
                "HB/ash608", suites=["standard", "trace"], max_iter=1000, rel_tol=1e-06
            ),
            LSQRDataset(
                "HB/ash85", suites=["standard", "trace"], max_iter=1000, rel_tol=1e-06
            ),
            LSQRDataset(
                "HB/ash958", suites=["standard", "trace"], max_iter=1000, rel_tol=1e-06
            ),
            LSQRDataset(
                "NYPA/Maragal_1",
                suites=["standard", "trace"],
                max_iter=1000,
                rel_tol=1e-06,
                rhs_index=0,
            ),
            LSQRDataset(
                "NYPA/Maragal_2",
                suites=["standard", "trace"],
                max_iter=1000,
                rel_tol=1e-06,
                rhs_index=0,
            ),
            LSQRDataset(
                "NYPA/Maragal_3",
                suites=["standard", "trace"],
                max_iter=1000,
                rel_tol=1e-06,
                rhs_index=0,
            ),
            LSQRDataset(
                "NYPA/Maragal_4",
                suites=["standard", "trace"],
                max_iter=1000,
                rel_tol=1e-06,
                rhs_index=0,
            ),
            LSQRDataset(
                "NYPA/Maragal_5",
                suites=["standard", "trace", "train"],
                max_iter=1000,
                rel_tol=1e-06,
                rhs_index=0,
            ),
            LSQRDataset(
                "NYPA/Maragal_6",
                suites=["standard", "trace"],
                max_iter=1000,
                rel_tol=1e-06,
                rhs_index=0,
            ),
        ]

    def generate(self, dataset: LSQRDataset):
        A_bin, b, has_real_rhs = fetch_suitesparse_linear_system(
            dataset.source_name,
            rhs_index=dataset.rhs_index,
        )
        if not has_real_rhs:
            # Adds a small amount of noise so that Ax != b
            rng = np.random.default_rng(0)
            noise_level = dataset.noise_amt * np.linalg.norm(b)
            noise = rng.standard_normal(b.shape) * noise_level
            b = b + noise

        b_bin = from_numpy(b)
        A = to_scipy(A_bin).tocoo()
        return DataInstance(
            inputs=[A_bin, b_bin],
            meta=dataset.benchmark_meta(),
            ref_outputs=[from_scipy(np.abs(A))],
            ref_meta={
                "bnorm": float(np.linalg.norm(b)),
                "gradient_scale": float(np.linalg.norm(A.T @ b)),
            },
        )


class LSQRBenchmark(Benchmark):
    @property
    def name(self) -> str:
        return "lsqr"

    @property
    def pretty_name(self) -> str:
        return "Least Squares (LSQR)"

    @property
    def authors(self) -> list[Contributor]:
        return [Contributor("Benjamin Berol", "bberol3@gatech.edu")]

    @property
    def description(self) -> str:
        return (
            r"Solves least-squares problems to minimize the $\ell_2$-norm of the "
            "residual with the LSQR method. This method works even for rectangular and "
            "ill-conditioned systems. Each iteration requires only 2 sparse "
            "matrix-vector multiplications (SpMVs)."
        )

    @property
    def notes(self) -> str:
        return (
            "Hand written code based on the algorithm defined in Paige and Saunders' "
            "LSQR paper. Implementation structure was also based around the work of "
            'Michael Friedlander and Dominique Orban. "[LSQR] is analytically '
            "equivalent to the standard method of conjugate gradients, but possesses "
            "more favorable numerical properties... Numerical tests are described "
            "comparing LSQR with several other conjugate-gradient algorithms, "
            "indicating that LSQR is the most reliable algorithm when A is "
            'ill-conditioned." C. C. Paige and M. A. Saunders, "LSQR: An Algorithm for '
            'Sparse Linear Equations and Sparse Least Squares," ACM Transactions on '
            "Mathematical Software, vol. 8, no. 1, 1982, p. 43. The main computation "
            "of the algorithm is 2 SpMVs per iteration Av and ATu. Through sparsity "
            "the computation is lowered from two operations of O(n^2) to two O(nnz). "
            "This efficiency allows the algorithm to handle massive, ill-conditioned "
            "systems with very low storage requirements."
        )

    @property
    def correctness(self) -> str:
        return (
            "LSQR stops on either of Paige and Saunders' tests, a small residual "
            r"$\|b - Ax\|$ or a small gradient $\|A^\top(b - Ax)\|$"
            r"~\cite{paige1982lsqr}, so "
            "we check that the result passes one of them under any floating-point "
            r"reassociation~\cite[(2.6)]{higham_accuracy_1993}."
        )

    @property
    def references(self) -> list[Ref]:
        return [
            Ref(
                title=(
                    "LSQR: An Algorithm for Sparse Linear Equations and Sparse"
                    " Least Squares"
                ),
                authors=[
                    Author("Christopher C. Paige"),
                    Author("Michael A. Saunders"),
                ],
                journal="ACM Transactions on Mathematical Software",
                volume=8,
                number=1,
                pages="43-71",
                year=1982,
                url="https://web.stanford.edu/group/SOL/software/lsqr/lsqr-toms82a.pdf",
                doi="10.1145/355984.355989",
            ),
            Ref(
                title="pykrylov: A library of Krylov methods in pure Python",
                authors=[Author("Dominique Orban")],
                year=2015,
                url="https://github.com/PythonOptimizers/pykrylov/blob/master/pykrylov/lls/lsqr.py#L293",
            ),
        ]

    @property
    def ai_disclosure(self) -> str:
        return (
            "No generative AI was used to write the benchmark function itself. "
            "Generative AI was used to debug code. This statement was written by hand."
        )

    @property
    def suites(self) -> list[str]:
        return ["solvers", "iterative-fixed"]

    @property
    def concepts(self) -> str:
        return (
            """
        <ccs2012>
        <concept>
        <concept_id>10002950.10003705.10003707</concept_id>
        <concept_desc>Mathematics of computing~Solvers</concept_desc>
        <concept_significance>500</concept_significance>
        </concept>
        <concept>
        <concept_id>10002950.10003705.10011686</concept_id>
        <concept_desc>Mathematics of computing~"""
            "Mathematical software performance"
            """</concept_desc>
        <concept_significance>500</concept_significance>
        </concept>
        <concept>
        <concept_id>10002950.10003714.10003715</concept_id>
        <concept_desc>Mathematics of computing~Numerical analysis</concept_desc>
        <concept_significance>500</concept_significance>
        </concept>
        </ccs2012>
        """
        )

    @property
    def generators(self):
        return [LSQRTestGenerator(), LSQRSuiteSparseGenerator()]

    def check(self, param):
        for item in self._output:
            assert isinstance(item, BinsparseTensor), (
                "Output must be in binsparse format"
            )

        A_bin, b_bin = self._input
        try:
            A_coo = to_scipy(A_bin).tocoo()
        except TypeError:
            A_coo = scipy_sparse.coo_array(to_numpy(A_bin))
        A = pydata_sparse.COO(
            coords=np.stack((A_coo.row, A_coo.col)),
            data=A_coo.data,
            shape=A_coo.shape,
        )
        assert self._ref_outputs is not None, "No cached absolute matrix"
        assert self._ref_meta is not None, "No cached reference norms"
        abs_A = to_sparse(self._ref_outputs[0])
        b = to_numpy(b_bin)
        x_sol = to_numpy(self._output[0])
        residual = b - A @ x_sol
        roundoff = summation_error_bound(
            np,
            A.shape[1] + 1,
            abs_A @ np.abs(x_sol),
            np.result_type(A.dtype, x_sol.dtype),
        )
        roundoff += operation_error_bound(np, residual, residual.dtype)
        rnorm = np.linalg.norm(residual)
        rbound = np.linalg.norm(roundoff)
        rbound += summation_error_bound(
            np, residual.size + 2, rnorm + rbound, residual.dtype
        )
        assert np.isfinite(rnorm) and np.isfinite(rbound), (
            "Non-finite residual or error bound"
        )
        if self._ref_meta and self._ref_meta.get("convergence") == "residual":
            assert rnorm < 1e-5 * self._ref_meta["bnorm"] + 1e-5 + rbound
            return

        # Least squares is solved when A.T @ (b - Ax) is small.
        g = A.T @ residual
        # Propagate the residual error through A.T, then add the new dot-product error.
        roundoff = abs_A.T @ roundoff + summation_error_bound(
            np, A.shape[0] + 1, abs_A.T @ np.abs(residual), g.dtype
        )
        gradient = np.linalg.norm(g)
        bound = np.linalg.norm(roundoff)
        bound += summation_error_bound(np, g.size + 2, gradient + bound, g.dtype)
        assert np.isfinite(gradient) and np.isfinite(bound), (
            "Non-finite gradient or error bound"
        )
        scale = self._ref_meta["gradient_scale"]
        if self._ref_meta and self._ref_meta.get("convergence") == "gradient":
            assert gradient < 1e-5 * scale + 1e-5 + bound
            return

        # LSQR stops on either of Paige and Saunders' tests: a residual small
        # relative to ||b|| + ||A|| ||x||, or a gradient small relative to
        # ||A|| ||r||. ||A||_F bounds the estimate LSQR itself uses.
        rel_tol = (self._meta or {}).get("rel_tol", 1e-6)
        Anorm = np.linalg.norm(A_coo.tocsr().data)
        xnorm = np.linalg.norm(x_sol)
        residual_limit = rel_tol * (self._ref_meta["bnorm"] + Anorm * xnorm) + rbound
        gradient_limit = rel_tol * Anorm * (rnorm + rbound) + bound
        assert rnorm <= residual_limit or gradient <= gradient_limit, (
            f"LSQR did not converge for {param.dataset.name}: residual {rnorm} "
            f"(limit {residual_limit}), gradient {gradient} (limit {gradient_limit})"
        )

    def benchmark(self, xp, meta: dict, A, b):
        tolerance = meta.get("rel_tol", 1e-6)
        conlim = meta.get("conlim", 1.0e8)
        max_iter = meta.get("max_iter", 1000)
        exit = 0

        u = b
        beta = xp.sqrt(xp.sum(xp.multiply(u, u)))
        u = u / beta

        v = A.T @ u
        alpha = xp.sqrt(xp.sum(xp.multiply(v, v)))
        v = v / alpha

        solution_is_zero = False
        bnorm = beta
        ctol = 1 / conlim

        Arnorm = alpha * beta
        if Arnorm == 0:
            solution_is_zero = True

        w = v
        x = xp.zeros(A.shape[1])
        phi_bar = beta
        rho_bar = alpha
        it = 0

        # An approximation of the Frobenius norm of A squared using an
        # iterative update by summing the squares of the scalars alpha and beta
        Anorm_sq = beta**2

        # An approximation of the vector norm of x squared based on the
        # step size contributing each iteration
        xnorm_sq = 0

        # The Fronbenius norm squared of the matrix of search directions
        # updated by adding the squared norm of each search direction
        dnorm_sq = 0

        # An approximation of the condition number of A found by multiplying
        # Anorm by sqrt(ddnorm)
        Acond = 0

        while it < max_iter and not solution_is_zero:
            it += 1

            u = A @ v - alpha * u

            beta = xp.sqrt(xp.sum(xp.multiply(u, u)))
            u = u / beta

            v = A.T @ u - beta * v
            alpha = xp.sqrt(xp.sum(xp.multiply(v, v)))
            v = v / alpha

            rho = xp.sqrt(rho_bar**2 + beta**2)
            c = rho_bar / rho
            s = beta / rho
            theta = s * alpha
            rho_bar = -c * alpha
            phi = c * phi_bar
            phi_bar *= s
            step = phi / rho

            x += step * w

            dk = 1.0 / rho * w
            dnorm_sq += xp.sum(xp.multiply(dk, dk))

            w = v - (theta / rho) * w

            # Estimate for the size of the residual r = b - Ax
            rnorm = abs(phi_bar)

            # Estimate of the norm of the gradient ATr
            Arnorm = alpha * abs(phi_bar * c)

            Anorm_sq += alpha**2 + beta**2
            Anorm = xp.sqrt(Anorm_sq)

            xnorm_sq += step**2
            xnorm = xp.sqrt(xnorm_sq)

            Acond = Anorm * xp.sqrt(dnorm_sq)

            test1 = rnorm / bnorm
            test2 = Arnorm / (Anorm * rnorm)
            test3 = 1 / Acond

            reltol = tolerance * Anorm * xnorm / bnorm + tolerance

            # Exits if the condition number grows too high
            if test3 <= ctol:
                exit = 3
            # Exits if the gradient is small so the min has been found
            if test2 <= tolerance:
                exit = 2
            # Exits if the residual is small so we have found the solution
            if test1 <= reltol:
                exit = 1

            if exit > 0:
                break

        return x
