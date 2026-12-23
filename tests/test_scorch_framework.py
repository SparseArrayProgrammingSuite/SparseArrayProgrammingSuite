import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scorch")

from frameworks import saps_scorch  # noqa: E402
from frameworks.saps_scorch import ScorchFramework  # noqa: E402


@pytest.fixture
def xp():
    return ScorchFramework()


def _refuse(*args, **kwargs):
    raise AssertionError("Scorch was called")


def test_broadcast_label_falls_back(xp, monkeypatch):
    # SAPS broadcasts B's size-1 j against A's; scorch.einsum refuses mismatched sizes.
    monkeypatch.setattr(saps_scorch.scorch, "einsum", _refuse)
    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = torch.tensor([2.0])

    result = xp.einsum("C[i] += A[i,j] * B[j]", A=a.to_sparse(), B=b)

    torch.testing.assert_close(torch.as_tensor(result).to_dense(), (a * b).sum(dim=1))


@pytest.mark.parametrize(
    "layout", [torch.sparse_csr, torch.sparse_csc, torch.sparse_coo, torch.strided]
)
def test_nonzero_keeps_layout(layout):
    dense = torch.tensor([[0, 2], [3, 0]])
    array = {
        torch.sparse_csr: dense.to_sparse_csr,
        torch.sparse_csc: dense.to_sparse_csc,
        torch.sparse_coo: dense.to_sparse,
        torch.strided: lambda: dense,
    }[layout]()

    result = saps_scorch._nonzero(array)

    assert result.layout == layout
    assert result.dtype == torch.bool
    torch.testing.assert_close(result.to_dense(), dense != 0)


def test_or_reduction_with_sparse_result(xp, monkeypatch):
    # Scorch returns a sparse product of sparse operands; torch has no sparse != 0.
    def einsum(equation, *operands):
        dense = (operand.to_dense() for operand in operands)
        return torch.einsum(equation, *dense).to_sparse_csr()

    monkeypatch.setattr(saps_scorch.scorch, "einsum", einsum)
    a = torch.tensor([[True, False], [False, False]])
    b = torch.tensor([[False, True], [False, True]])

    result = xp.einsum(
        "C[i,k] |= A[i,j] & B[j,k]", A=a.to_sparse_csr(), B=b.to_sparse_csr()
    )

    assert result.layout == torch.sparse_csr
    torch.testing.assert_close(result.to_dense(), (a.long() @ b.long()) != 0)


def test_matmul_falls_back_for_dtypes_scorch_refuses(xp, monkeypatch):
    monkeypatch.setattr(saps_scorch.scorch, "matmul", _refuse)
    a = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float16)
    b = torch.ones((2, 2), dtype=torch.float16)

    result = xp.matmul(a.to_sparse(), b)

    torch.testing.assert_close(result.to_dense(), a @ b)
