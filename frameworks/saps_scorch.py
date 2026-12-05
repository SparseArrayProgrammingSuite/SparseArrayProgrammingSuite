"""SAPS adapter for Scorch (https://github.com/bobbyyyan/scorch).

The PyTorch adapter (saps_pytorch.PytorchFramework) with three changes:

- einsum and matmul with a sparse operand run scorch.einsum and scorch.matmul, in
  the operands' promoted dtype;
- compile is the identity;
- a Scorch result becomes the tensor PyTorch would return: CSR and COO results
  stay sparse, and other formats become dense.

Everything else is PytorchFramework's, including the float64 default dtype and
its dense fallbacks: from_binsparse densifies arrays with a nonzero fill value,
and linalg.solve, linalg.norm, where and the logical ops densify sparse operands
(saps_pytorch.py says when).

Install Scorch from an editable source checkout, as ``pixi run -e scorch
install-scorch`` does (scripts/install_editable_git.py explains why; PyPI's
``scorch`` is an unrelated package). It builds a C++ extension against the
installed torch and JIT-compiles kernels with a C++ compiler and OpenMP at run
time. Scorch has no GPU backend.
"""

import scorch
import torch
from saps_pytorch import _WIDE_UNSIGNED, PytorchFramework, _is_sparse_tensor

from saps_framework.einsum import Access

# Value dtypes Scorch's generated kernels take.
_SCORCH_DTYPES = frozenset(
    {torch.float32, torch.float64, torch.int32, torch.int64, torch.int8, torch.uint8}
)


def _to_torch(result):
    """A Scorch result as the torch tensor PyTorch would return: sparse stays sparse."""
    if not isinstance(result, scorch.STensor):
        return result  # scorch.matmul on torch CSR operands already returns torch CSR
    shape = tuple(result.logical_shape)
    in_order = list(result.mode_order) == list(range(result.dim()))
    levels = str(result.format).split(",")
    if levels == ["d", "s"] and in_order:  # CSR
        crow, col = result.index.mode_indices[1]
        return torch.sparse_csr_tensor(crow, col, result.values, shape)
    if all(level == "o" for level in levels) and in_order:  # COO
        coords = torch.stack([level[0].long() for level in result.index.mode_indices])
        return torch.sparse_coo_tensor(coords, result.values, shape)
    return result.to_torch()  # any other format: dense, as before


class ScorchFramework(PytorchFramework):
    def compile(self, func):
        return func

    @staticmethod
    def _native_einsum(reduction, contraction, kwargs):
        equation, leaves, bitwise = contraction
        arrays = [kwargs[leaf.tns] for leaf in leaves if isinstance(leaf, Access)]
        if not any(_is_sparse_tensor(array) for array in arrays):
            return PytorchFramework._native_einsum(reduction, contraction, kwargs)
        # scorch.einsum multiplies all operands and sums the dropped indices: it needs a
        # nonempty output, no repeated index within an operand, one value dtype Scorch
        # takes, and COO, CSR or dense layouts. Anything else goes to SAPS's evaluator.
        if not all(isinstance(leaf, Access) for leaf in leaves):
            return NotImplemented
        inputs, output = equation.split("->")
        terms = inputs.split(",")
        if not output or any(not t or len(set(t)) != len(t) for t in terms):
            return NotImplemented
        if any(array.layout == torch.sparse_csc for array in arrays):
            return NotImplemented
        boolean = all(array.dtype == torch.bool for array in arrays)
        logical_reduction = reduction in {"|", "or"}
        if (bitwise or logical_reduction) and not boolean:
            return NotImplemented
        dtype = arrays[0].dtype
        for array in arrays[1:]:
            if dtype in _WIDE_UNSIGNED or array.dtype in _WIDE_UNSIGNED:
                return NotImplemented
            dtype = torch.promote_types(dtype, array.dtype)
        if not dtype.is_floating_point and not dtype.is_complex:
            if not boolean and len(arrays) > 1 and dtype != torch.int64:
                return NotImplemented  # keep overflow in narrow integer products
            dtype = torch.int64  # summing booleans counts matches
        if dtype not in _SCORCH_DTYPES:
            return NotImplemented
        result = _to_torch(scorch.einsum(equation, *(a.to(dtype) for a in arrays)))
        return result != 0 if logical_reduction else result

    def matmul(self, x1, x2, /):
        if not (_is_sparse_tensor(x1) or _is_sparse_tensor(x2)):
            return super().matmul(x1, x2)
        dtype = torch.promote_types(x1.dtype, x2.dtype)
        return _to_torch(scorch.matmul(x1.to(dtype), x2.to(dtype)))


xp = ScorchFramework()
