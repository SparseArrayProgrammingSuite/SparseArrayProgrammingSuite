import json
import logging
import operator
import os
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np

from saps_smart import SmartSparseFramework, WrappedArray

from saps_framework import Framework


def _get_or_add_record(records: list[dict], key: str, value: str, defaults: dict):
    for record in records:
        if record.get(key) == value:
            return record
    record = {key: value, **defaults}
    records.append(record)
    return record


def _write_statistics_tags(
    statistics_path: Path,
    benchmark_name: str,
    generator_name: str,
    dataset_name: str,
    dataset_file: str,
    dataset_freshness: str,
    tags: list[str],
    metrics: dict | None = None,
):
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    if statistics_path.exists():
        document = json.loads(statistics_path.read_text(encoding="utf-8"))
    else:
        document = {"benchmarks": []}

    benchmark = _get_or_add_record(
        document.setdefault("benchmarks", []),
        "name",
        benchmark_name,
        {"statistics": [], "generators": []},
    )
    benchmark.setdefault("statistics", [])

    generator = _get_or_add_record(
        benchmark.setdefault("generators", []),
        "name",
        generator_name,
        {"statistics": [], "datasets": []},
    )
    generator.setdefault("statistics", [])

    dataset = _get_or_add_record(
        generator.setdefault("datasets", []),
        "name",
        dataset_name,
        {
            "file": dataset_file,
            "freshness": dataset_freshness,
            "statistics": [],
        },
    )
    dataset["file"] = dataset_file
    dataset["freshness"] = dataset_freshness
    dataset["statistics"] = sorted({*dataset.get("statistics", []), *tags})
    if metrics is not None:
        dataset["metrics"] = metrics

    document["benchmarks"] = sorted(
        document.get("benchmarks", []),
        key=lambda record: record["name"],
    )
    for record in document["benchmarks"]:
        record["generators"] = sorted(
            record.get("generators", []),
            key=lambda generator: generator["name"],
        )
        for generator in record["generators"]:
            generator["datasets"] = sorted(
                generator.get("datasets", []),
                key=lambda dataset: dataset["name"],
            )

    statistics_path.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    logging.getLogger("saps.work").info(
        "traced %s.%s.%s: %s",
        benchmark_name,
        generator_name,
        dataset_name,
        ", ".join(tags),
    )


_ELEMENTWISE_OPERATORS = {
    "abs",
    "acos",
    "acosh",
    "add",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "bitwise_and",
    "bitwise_invert",
    "bitwise_left_shift",
    "bitwise_or",
    "bitwise_right_shift",
    "bitwise_xor",
    "cos",
    "cosh",
    "divide",
    "equal",
    "floor_divide",
    "greater",
    "greater_equal",
    "less",
    "less_equal",
    "log",
    "log1p",
    "log2",
    "log10",
    "logaddexp",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "multiply",
    "negative",
    "not_equal",
    "positive",
    "power",
    "remainder",
    "replace",
    "sin",
    "sinh",
    "sqrt",
    "subtract",
    "tan",
    "tanh",
    "where",
}

_REDUCTION_OPERATORS = {
    "all",
    "any",
    "argmax",
    "argmin",
    "conv",
    "count_nonzero",
    "dot",
    "einsum",
    "max",
    "mean",
    "min",
    "pool",
    "prod",
    "std",
    "sum",
    "tensordot",
    "var",
}

_ARRAY_METHOD_FALLBACKS = {
    "astype",
    "flatten",
    "reshape",
    "squeeze",
    "sum",
    "transpose",
}


def _array_method_fallback(name):
    def fallback(array, *args, **kwargs):
        return getattr(array, name)(*args, **kwargs)

    return fallback


def _densify_for_numpy(value):
    if hasattr(value, "todense"):
        return value.todense()
    return value


def _numpy_fallback(name):
    func = getattr(np, name)

    def fallback(*args, **kwargs):
        args = tuple(_densify_for_numpy(arg) for arg in args)
        kwargs = {key: _densify_for_numpy(value) for key, value in kwargs.items()}
        return func(*args, **kwargs)

    return fallback


_NUMPY_FALLBACKS = {
    "arange",
    "argsort",
    "sort",
    "take",
}


def _row_nnz_stats(array):
    if getattr(array, "ndim", None) != 2:
        return None
    nrows = array.shape[0]
    if nrows == 0:
        return None
    if hasattr(array, "asformat"):
        counts = np.bincount(array.asformat("coo").coords[0], minlength=nrows)
    else:
        counts = np.count_nonzero(array, axis=1)
    return {
        "max_nnz_per_row": int(counts.max()),
        "mean_nnz_per_row": float(counts.mean()),
        "std_nnz_per_row": float(counts.std()),
    }


def _fill_is_nonzero(value) -> bool:
    if value is None:
        return False
    try:
        return bool(value != 0)
    except ValueError:
        return True


def tags_from_stats(stats: dict) -> list[str]:
    tensors = stats.get("tensors", [])
    operators = set(stats.get("operators", {}))
    operator_names = {op.rsplit(".", 1)[-1] for op in operators}
    arg_counts = [
        count
        for counts in stats.get("operator_arg_counts", {}).values()
        for count in counts
    ]
    operand_stats = [
        operands
        for invocations in stats.get("operator_operand_stats", {}).values()
        for operands in invocations
    ]

    tags: set[str] = set()

    if any(t.get("ndim", 0) >= 5 for t in tensors):
        tags.add("high-dimensional")
    if any(t.get("ndim", 0) >= 3 for t in tensors):
        tags.add("tensor")
    if any(count >= 5 for count in arg_counts):
        tags.add("large-query")

    transcendental_ops = {
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "cos",
        "cosh",
        "exp",
        "expm1",
        "log",
        "log1p",
        "log2",
        "log10",
        "logaddexp",
        "power",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
    }
    shape_ops = {
        "broadcast_to",
        "concatenate",
        "concat",
        "expand_dims",
        "flatten",
        "moveaxis",
        "permute_dims",
        "ravel",
        "reshape",
        "squeeze",
        "stack",
        "transpose",
    }
    fancy_ops = {
        "all",
        "any",
        "bitwise_and",
        "bitwise_invert",
        "bitwise_left_shift",
        "bitwise_or",
        "bitwise_right_shift",
        "bitwise_xor",
        "equal",
        "greater",
        "greater_equal",
        "less",
        "less_equal",
        "logical_and",
        "logical_not",
        "logical_or",
        "logical_xor",
        "max",
        "maximum",
        "min",
        "minimum",
        "not_equal",
        "replace",
        "sort",
        "where",
    }
    index_ops = {"getitem", "setitem", "take", "nonzero", "argwhere"}
    linalg_ops = {
        "cholesky",
        "dot",
        "eig",
        "inv",
        "matmul",
        "norm",
        "pinv",
        "qr",
        "solve",
        "svd",
        "tensordot",
    }
    elementary_ops = {
        "add",
        "divide",
        "floor_divide",
        "multiply",
        "negative",
        "positive",
        "remainder",
        "subtract",
    }

    if operator_names.intersection(transcendental_ops):
        tags.add("transcendental-ops")
    if operator_names.intersection(shape_ops):
        tags.add("shape-ops")
    if operator_names.intersection(fancy_ops):
        tags.add("fancy-ops")
    if index_ops.intersection(operator_names) or {
        "array.getitem",
        "array.setitem",
    }.intersection(operators):
        tags.add("index-ops")
    if any(op.startswith("linalg.") for op in operators) or operator_names.intersection(
        linalg_ops
    ):
        tags.add("linalg-ops")
    if operator_names.intersection(elementary_ops) and not tags.intersection(
        {
            "transcendental-ops",
            "shape-ops",
            "fancy-ops",
            "index-ops",
            "linalg-ops",
        }
    ):
        tags.add("elementary-ops")

    if any(_fill_is_nonzero(t.get("fill_value")) for t in tensors):
        tags.add("nonzero-fill")

    sparsities = [t.get("sparsity") for t in tensors if t.get("sparsity") is not None]
    if sparsities and all(sparsity == 1 for sparsity in sparsities):
        tags.add("dense")
    if any(t.get("sparsity") is not None and t["sparsity"] <= 0.01 for t in tensors):
        tags.add("hypersparse")
    if any(
        sum(
            1
            for operand in operands
            if operand.get("sparsity") is not None and operand["sparsity"] < 1
        )
        >= 2
        for operands in operand_stats
    ):
        tags.add("dynamic-sparsity")

    return sorted(f"feature-{tag}" for tag in tags)


def _distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def metrics_from_stats(stats: dict) -> dict:
    tensors = stats.get("tensors", [])
    input_count = stats.get("input_tensor_count", 0)

    op_counts = {key: int(count) for key, count in stats.get("operators", {}).items()}

    op_sparsity: dict[str, dict] = {}
    for key, invocations in stats.get("operator_operand_stats", {}).items():
        sparsities = [
            operand["sparsity"]
            for operands in invocations
            for operand in operands
            if operand.get("sparsity") is not None
        ]
        distribution = _distribution(sparsities)
        if distribution is not None:
            op_sparsity[key] = distribution

    def _nnz_distribution(records: list[dict]) -> dict | None:
        return _distribution([t["nnz"] for t in records if t.get("nnz") is not None])

    tensor_nnz = {
        "input": _nnz_distribution(tensors[:input_count]),
        "derived": _nnz_distribution(tensors[input_count:]),
    }

    return {
        "op_counts": op_counts,
        "op_sparsity": op_sparsity,
        "tensor_nnz": tensor_nnz,
    }


class TaggedArray:
    __array_priority__ = 1000

    def __init__(
        self,
        array,
        framework: "TaggerFramework",
        elementwise_ops_since_reduction: int = 0,
    ):
        self.array = array
        self.framework = framework
        self.mod = framework
        self.elementwise_ops_since_reduction = elementwise_ops_since_reduction

    def __repr__(self):
        return repr(self.array)

    def __len__(self):
        return len(self.array)

    @property
    def shape(self):
        return self.array.shape

    @property
    def dtype(self):
        return self.array.dtype

    @property
    def ndim(self):
        return self.array.ndim

    def __iter__(self):
        for item in self.array:
            yield self.framework._wrap(
                item,
                elementwise_ops_since_reduction=(self.elementwise_ops_since_reduction),
            )

    def __getitem__(self, key):
        self.framework._record_operation("array", "getitem", (self, key), {})
        result_lineage = self.framework._result_elementwise_count(
            "array", "getitem", (self, key), {}
        )
        return self.framework._wrap(
            self.array[key], elementwise_ops_since_reduction=result_lineage
        )

    def __setitem__(self, key, value):
        self.framework._record_operation("array", "setitem", (self, key, value), {})
        self.array[self.framework._unwrap(key)] = self.framework._unwrap(value)

    def __array__(self, dtype=None):
        data = np.asarray(self.array)
        if dtype is not None:
            return data.astype(dtype)
        return data

    def __array_namespace__(self, *, api_version=None):
        # xpx.at writes in place only to arrays that declare a namespace.
        return self.framework

    def __getattr__(self, name):
        attr = getattr(self.array, name)
        if callable(attr):

            @wraps(attr)
            def wrapped(*args, **kwargs):
                self.framework._record_operation("array", name, (self, *args), kwargs)
                result_lineage = self.framework._result_elementwise_count(
                    "array", name, (self, *args), kwargs
                )
                args = self.framework._unwrap(args)
                kwargs = self.framework._unwrap_kwargs(kwargs)
                return self.framework._wrap(
                    attr(*args, **kwargs),
                    elementwise_ops_since_reduction=result_lineage,
                )

            return wrapped
        return self.framework._wrap(
            attr,
            elementwise_ops_since_reduction=(self.elementwise_ops_since_reduction),
        )

    def _unary_operator(self, name, op):
        self.framework._record_operation("", name, (self,), {})
        result_lineage = self.framework._result_elementwise_count("", name, (self,), {})
        return self.framework._wrap(
            op(self.array),
            elementwise_ops_since_reduction=result_lineage,
        )

    def _binary_operator(self, name, op, left, right):
        self.framework._record_operation("", name, (left, right), {})
        result_lineage = self.framework._result_elementwise_count(
            "", name, (left, right), {}
        )
        return self.framework._wrap(
            op(self.framework._unwrap(left), self.framework._unwrap(right)),
            elementwise_ops_since_reduction=result_lineage,
        )

    def _unary_function(self, name):
        return self._unary_operator(name, getattr(np, name))

    def _binary_function(self, name, other):
        return self._binary_operator(name, getattr(np, name), self, other)

    def __add__(self, other):
        return self._binary_operator("add", operator.add, self, other)

    def __radd__(self, other):
        return self._binary_operator("add", operator.add, other, self)

    def __sub__(self, other):
        return self._binary_operator("subtract", operator.sub, self, other)

    def __rsub__(self, other):
        return self._binary_operator("subtract", operator.sub, other, self)

    def __mul__(self, other):
        return self._binary_operator("multiply", operator.mul, self, other)

    def __rmul__(self, other):
        return self._binary_operator("multiply", operator.mul, other, self)

    def __abs__(self):
        return self._unary_operator("abs", operator.abs)

    def __pos__(self):
        return self._unary_operator("positive", operator.pos)

    def __neg__(self):
        return self._unary_operator("negative", operator.neg)

    def __invert__(self):
        return self._unary_operator("bitwise_invert", operator.invert)

    def __and__(self, other):
        return self._binary_operator("bitwise_and", operator.and_, self, other)

    def __rand__(self, other):
        return self._binary_operator("bitwise_and", operator.and_, other, self)

    def __lshift__(self, other):
        return self._binary_operator("bitwise_left_shift", operator.lshift, self, other)

    def __rlshift__(self, other):
        return self._binary_operator("bitwise_left_shift", operator.lshift, other, self)

    def __or__(self, other):
        return self._binary_operator("bitwise_or", operator.or_, self, other)

    def __ror__(self, other):
        return self._binary_operator("bitwise_or", operator.or_, other, self)

    def __rshift__(self, other):
        return self._binary_operator(
            "bitwise_right_shift", operator.rshift, self, other
        )

    def __rrshift__(self, other):
        return self._binary_operator(
            "bitwise_right_shift", operator.rshift, other, self
        )

    def __xor__(self, other):
        return self._binary_operator("bitwise_xor", operator.xor, self, other)

    def __rxor__(self, other):
        return self._binary_operator("bitwise_xor", operator.xor, other, self)

    def __truediv__(self, other):
        return self._binary_operator("divide", operator.truediv, self, other)

    def __rtruediv__(self, other):
        return self._binary_operator("divide", operator.truediv, other, self)

    def __floordiv__(self, other):
        return self._binary_operator("floor_divide", operator.floordiv, self, other)

    def __rfloordiv__(self, other):
        return self._binary_operator("floor_divide", operator.floordiv, other, self)

    def __mod__(self, other):
        return self._binary_operator("remainder", operator.mod, self, other)

    def __rmod__(self, other):
        return self._binary_operator("remainder", operator.mod, other, self)

    def __pow__(self, other):
        return self._binary_operator("power", operator.pow, self, other)

    def __rpow__(self, other):
        return self._binary_operator("power", operator.pow, other, self)

    def __matmul__(self, other):
        return self._binary_operator("matmul", operator.matmul, self, other)

    def __rmatmul__(self, other):
        return self._binary_operator("matmul", operator.matmul, other, self)

    def __sin__(self):
        return self._unary_function("sin")

    def __sinh__(self):
        return self._unary_function("sinh")

    def __cos__(self):
        return self._unary_function("cos")

    def __cosh__(self):
        return self._unary_function("cosh")

    def __tan__(self):
        return self._unary_function("tan")

    def __tanh__(self):
        return self._unary_function("tanh")

    def __asin__(self):
        return self._unary_function("asin")

    def __asinh__(self):
        return self._unary_function("asinh")

    def __acos__(self):
        return self._unary_function("acos")

    def __acosh__(self):
        return self._unary_function("acosh")

    def __atan__(self):
        return self._unary_function("atan")

    def __atanh__(self):
        return self._unary_function("atanh")

    def __atan2__(self, other):
        return self._binary_function("atan2", other)

    def _scalar_value(self):
        value = self.array
        if hasattr(value, "todense"):
            value = value.todense()
        if hasattr(value, "item"):
            return value.item()
        return value

    def __complex__(self):
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to complex.")
        return complex(self._scalar_value())

    def __float__(self):
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to float.")
        return float(self._scalar_value())

    def __int__(self):
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to int.")
        return int(self._scalar_value())

    def __bool__(self):
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to bool.")
        return bool(self._scalar_value())

    def __index__(self) -> int:
        if self.ndim != 0:
            raise ValueError("Cannot convert non-scalar tensor to index.")
        return operator.index(self.__int__())

    def __log__(self):
        return self._unary_function("log")

    def __log1p__(self):
        return self._unary_function("log1p")

    def __log2__(self):
        return self._unary_function("log2")

    def __log10__(self):
        return self._unary_function("log10")

    def __logaddexp__(self, other):
        return self._binary_function("logaddexp", other)

    def __logical_and__(self, other):
        return self._binary_function("logical_and", other)

    def __logical_or__(self, other):
        return self._binary_function("logical_or", other)

    def __logical_xor__(self, other):
        return self._binary_function("logical_xor", other)

    def __logical_not__(self):
        return self._unary_function("logical_not")

    def __lt__(self, other):
        return self._binary_operator("less", operator.lt, self, other)

    def __le__(self, other):
        return self._binary_operator("less_equal", operator.le, self, other)

    def __gt__(self, other):
        return self._binary_operator("greater", operator.gt, self, other)

    def __ge__(self, other):
        return self._binary_operator("greater_equal", operator.ge, self, other)

    def __eq__(self, other):
        return self._binary_operator("equal", operator.eq, self, other)

    def __ne__(self, other):
        return self._binary_operator("not_equal", operator.ne, self, other)


class TaggedLinalg:
    def __init__(self, linalg, framework: "TaggerFramework", namespace: str):
        self.linalg = linalg
        self.framework = framework
        self.namespace = namespace

    def __getattr__(self, name):
        attr = getattr(self.linalg, name)
        if callable(attr):

            @wraps(attr)
            def wrapped(*args, **kwargs):
                self.framework._record_operation(self.namespace, name, args, kwargs)
                result_lineage = self.framework._result_elementwise_count(
                    self.namespace, name, args, kwargs
                )
                args = self.framework._unwrap(args)
                kwargs = self.framework._unwrap_kwargs(kwargs)
                return self.framework._wrap(
                    attr(*args, **kwargs),
                    elementwise_ops_since_reduction=result_lineage,
                )

            return wrapped
        return attr


class TaggerFramework(Framework):
    def __init__(self, wrapped: Framework | None = None):
        self.wrapped = wrapped or SmartSparseFramework()
        self.stats: dict[str, Any] = {
            "operators": {},
            "operator_arg_counts": {},
            "operator_operand_stats": {},
            "tensors": [],
            "input_tensor_count": 0,
        }

    def reset_stats(self):
        self.stats["operators"].clear()
        self.stats["operator_arg_counts"].clear()
        self.stats["operator_operand_stats"].clear()
        self.stats["tensors"].clear()
        self.stats["input_tensor_count"] = 0

    @property
    def tags(self) -> list[str]:
        return tags_from_stats(self.stats)

    @property
    def metrics(self) -> dict:
        return metrics_from_stats(self.stats)

    def _record_operation(self, namespace, name, args, kwargs):
        key = f"{namespace}.{name}" if namespace else name
        self.stats["operators"][key] = self.stats["operators"].get(key, 0) + 1
        self.stats["operator_arg_counts"].setdefault(key, []).append(
            len(args) + len(kwargs)
        )
        self.stats["operator_operand_stats"].setdefault(key, []).append(
            self._operand_stats(args, kwargs)
        )

    def _tensor_stats(self, array, elementwise_ops_since_reduction=0):
        # Describe a wrapped tensor by its storage: a dense array's remembered
        # fill value isn't a sparse format feature.
        if isinstance(array, WrappedArray):
            array = array.array
        shape = array.shape
        if shape is not None:
            shape = tuple(int(dim) for dim in shape)
        nnz = getattr(array, "nnz", None)
        if nnz is None and hasattr(array, "data"):
            data = array.data
            if hasattr(data, "size"):
                nnz = int(data.size)
        if nnz is None and hasattr(array, "size"):
            nnz = int(array.size)
        elif nnz is not None:
            nnz = int(nnz)

        size = getattr(array, "size", None)
        if size is None and shape is not None:
            size = int(np.prod(shape, dtype=np.int64))
        elif size is not None:
            size = int(size)

        sparsity = None
        sparsity_factor = None
        if size not in (None, 0) and nnz is not None:
            sparsity = nnz / size
            sparsity_factor = size / nnz if nnz != 0 else None

        fill_value = getattr(array, "fill_value", None)
        if hasattr(fill_value, "item"):
            fill_value = fill_value.item()

        return {
            "ndim": int(array.ndim),
            "shape": shape,
            "size": size,
            "nnz": nnz,
            "sparsity": sparsity,
            "sparsity_factor": sparsity_factor,
            "row_nnz": _row_nnz_stats(array),
            "fill_value": fill_value,
            "elementwise_ops_since_reduction": elementwise_ops_since_reduction,
        }

    def _record_tensor(self, array, elementwise_ops_since_reduction):
        self.stats["tensors"].append(
            self._tensor_stats(array, elementwise_ops_since_reduction)
        )

    def _operand_stats(self, args, kwargs):
        operands = []
        for value in list(args) + list(kwargs.values()):
            operands.extend(self._collect_operand_stats(value))
        return operands

    def _collect_operand_stats(self, value):
        if isinstance(value, TaggedArray):
            return [
                self._tensor_stats(value.array, value.elementwise_ops_since_reduction)
            ]
        if isinstance(value, list | tuple):
            operands = []
            for item in value:
                operands.extend(self._collect_operand_stats(item))
            return operands
        if isinstance(value, type):
            return []
        if hasattr(value, "ndim"):
            return [self._tensor_stats(value)]
        return []

    def _operand_elementwise_counts(self, args, kwargs):
        counts = []
        for value in list(args) + list(kwargs.values()):
            counts.extend(self._collect_elementwise_counts(value))
        return counts

    def _collect_elementwise_counts(self, value):
        if isinstance(value, TaggedArray):
            return [value.elementwise_ops_since_reduction]
        if isinstance(value, list | tuple):
            counts = []
            for item in value:
                counts.extend(self._collect_elementwise_counts(item))
            return counts
        return []

    def _operation_kind(self, namespace, name):
        if namespace == "linalg" or name in _REDUCTION_OPERATORS:
            return "reduction"
        if name == "matmul":
            return "reduction"
        if name in _ELEMENTWISE_OPERATORS:
            return "elementwise"
        return "preserve"

    def _result_elementwise_count(self, namespace, name, args, kwargs):
        counts = self._operand_elementwise_counts(args, kwargs)
        operand_count = max(counts, default=0)
        kind = self._operation_kind(namespace, name)
        if kind == "reduction":
            return 0
        if kind == "elementwise":
            return operand_count + 1
        return operand_count

    def _wrap(self, value, elementwise_ops_since_reduction=0):
        if isinstance(value, TaggedArray):
            return value
        if isinstance(value, list):
            return [
                self._wrap(
                    item,
                    elementwise_ops_since_reduction=elementwise_ops_since_reduction,
                )
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                self._wrap(
                    item,
                    elementwise_ops_since_reduction=elementwise_ops_since_reduction,
                )
                for item in value
            )
        if isinstance(value, dict):
            return value
        if hasattr(value, "ndim"):
            self._record_tensor(value, elementwise_ops_since_reduction)
            return TaggedArray(value, self, elementwise_ops_since_reduction)
        return value

    def _unwrap(self, value):
        if isinstance(value, TaggedArray):
            return value.array
        if isinstance(value, list):
            return [self._unwrap(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._unwrap(item) for item in value)
        return value

    def _unwrap_kwargs(self, kwargs):
        return {key: self._unwrap(value) for key, value in kwargs.items()}

    def from_binsparse(self, array):
        self._record_operation("", "from_binsparse", (array,), {})
        return self._wrap(self.wrapped.from_binsparse(array))

    def to_binsparse(self, array):
        self._record_operation("", "to_binsparse", (array,), {})
        return self.wrapped.to_binsparse(self._unwrap(array))

    def lazy(self, array):
        self._record_operation("", "lazy", (array,), {})
        result_lineage = self._result_elementwise_count("", "lazy", (array,), {})
        return self._wrap(
            self.wrapped.lazy(self._unwrap(array)),
            elementwise_ops_since_reduction=result_lineage,
        )

    def compute(self, array):
        self._record_operation("", "compute", (array,), {})
        result_lineage = self._result_elementwise_count("", "compute", (array,), {})
        return self._wrap(
            self.wrapped.compute(self._unwrap(array)),
            elementwise_ops_since_reduction=result_lineage,
        )

    def compile(self, func):
        compiled = self.wrapped.compile(func)
        metadata = getattr(func, "saps_metadata", None)

        @wraps(func)
        def tagged(*args, **kwargs):
            self.reset_stats()
            # Conversion happens before this callable. Include input tensors
            # even when the benchmark returns them without doing any operations.
            input_stats = self._operand_stats(args, kwargs)
            self.stats["tensors"].extend(input_stats)
            self.stats["input_tensor_count"] = len(input_stats)
            output = compiled(*args, **kwargs)
            if metadata is not None:
                self._write_tagger_stats(metadata)
            return output

        return tagged

    def _write_tagger_stats(self, metadata):
        stats_dir = os.environ.get("SAPS_TAGGER_STATS_DIR")
        statistics_path = os.environ.get("SAPS_STATISTICS_PATH")
        tags = self.tags
        metrics = self.metrics
        data = {
            "benchmark_name": metadata["benchmark_name"],
            "generator_name": metadata["generator_name"],
            "dataset_name": metadata["dataset_name"],
            "tags": tags,
            "metrics": metrics,
        }
        if stats_dir:
            path = Path(stats_dir)
            path.mkdir(parents=True, exist_ok=True)
            record_id = ".".join(
                metadata[key]
                for key in ("benchmark_name", "generator_name", "dataset_name")
            )
            safe_id = "".join(
                char if char.isalnum() or char in "._-" else "_" for char in record_id
            )
            output_path = path / f"{safe_id}.json"
            output_path.write_text(
                json.dumps(data, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        if statistics_path:
            _write_statistics_tags(
                Path(statistics_path),
                metadata["benchmark_name"],
                metadata["generator_name"],
                metadata["dataset_name"],
                metadata["dataset_file"],
                metadata["dataset_freshness"],
                tags,
                metrics,
            )

    def einsum(self, prgm, **kwargs):
        self._record_operation("", "einsum", (prgm,), kwargs)
        result_lineage = self._result_elementwise_count("", "einsum", (), kwargs)
        kwargs = self._unwrap_kwargs(kwargs)
        asarray = getattr(self.wrapped, "asarray", None)
        if asarray is not None:
            kwargs = {
                key: asarray(value) if hasattr(value, "ndim") else value
                for key, value in kwargs.items()
            }
        return self._wrap(
            self.wrapped.einsum(prgm, **kwargs),
            elementwise_ops_since_reduction=result_lineage,
        )

    def _call_wrapped(self, name, args, kwargs):
        self._record_operation("", name, args, kwargs)
        result_lineage = self._result_elementwise_count("", name, args, kwargs)
        return self._wrap(
            getattr(self.wrapped, name)(
                *self._unwrap(args), **self._unwrap_kwargs(kwargs)
            ),
            elementwise_ops_since_reduction=result_lineage,
        )

    def pad_constant(self, x, pad_width, *, fill_value=0):
        return self._call_wrapped(
            "pad_constant", (x, pad_width), {"fill_value": fill_value}
        )

    def pad_reflect(self, x, pad_width):
        return self._call_wrapped("pad_reflect", (x, pad_width), {})

    def pad_edge(self, x, pad_width):
        return self._call_wrapped("pad_edge", (x, pad_width), {})

    def pad_wrap(self, x, pad_width):
        return self._call_wrapped("pad_wrap", (x, pad_width), {})

    def unfold(self, x, kernel_shape, *, axes=None, strides=None, dilations=None):
        return self._call_wrapped(
            "unfold",
            (x, kernel_shape),
            {"axes": axes, "strides": strides, "dilations": dilations},
        )

    def padded_unfold(
        self,
        x,
        kernel_shape,
        *,
        axes=None,
        strides=None,
        dilations=None,
        padding=None,
        padding_mode="constant",
        fill_value=0,
    ):
        return self._call_wrapped(
            "padded_unfold",
            (x, kernel_shape),
            {
                "axes": axes,
                "strides": strides,
                "dilations": dilations,
                "padding": padding,
                "padding_mode": padding_mode,
                "fill_value": fill_value,
            },
        )

    def conv(
        self,
        x,
        w,
        *,
        strides=None,
        dilations=None,
        padding=None,
        padding_mode="constant",
        fill_value=0,
        group=1,
        combine="*",
        reduce="+",
    ):
        return self._call_wrapped(
            "conv",
            (x, w),
            {
                "strides": strides,
                "dilations": dilations,
                "padding": padding,
                "padding_mode": padding_mode,
                "fill_value": fill_value,
                "group": group,
                "combine": combine,
                "reduce": reduce,
            },
        )

    def pool(
        self,
        x,
        kernel_shape,
        *,
        reduce,
        strides=None,
        dilations=None,
        padding=None,
        padding_mode="constant",
        fill_value=0,
    ):
        return self._call_wrapped(
            "pool",
            (x, kernel_shape),
            {
                "reduce": reduce,
                "strides": strides,
                "dilations": dilations,
                "padding": padding,
                "padding_mode": padding_mode,
                "fill_value": fill_value,
            },
        )

    def replace(self, arr, old, new):
        self._record_operation("", "replace", (arr, old, new), {})
        result_lineage = self._result_elementwise_count(
            "", "replace", (arr, old, new), {}
        )
        return self._wrap(
            self.wrapped.replace(*(self._unwrap(value) for value in (arr, old, new))),
            elementwise_ops_since_reduction=result_lineage,
        )

    @property
    def linalg(self):
        return TaggedLinalg(self.wrapped.linalg, self, "linalg")

    def __getattr__(self, name):
        if name in _NUMPY_FALLBACKS:
            attr = _numpy_fallback(name)
        else:
            try:
                attr = getattr(self.wrapped, name)
            except AttributeError:
                if name in _ARRAY_METHOD_FALLBACKS:
                    attr = _array_method_fallback(name)
                else:
                    raise
        if isinstance(attr, type):
            return attr
        if name in {"fft", "linalg"}:
            return TaggedLinalg(attr, self, name)
        if callable(attr):

            @wraps(attr)
            def wrapped(*args, **kwargs):
                self._record_operation("", name, args, kwargs)
                result_lineage = self._result_elementwise_count("", name, args, kwargs)
                args = self._unwrap(args)
                kwargs = self._unwrap_kwargs(kwargs)
                return self._wrap(
                    attr(*args, **kwargs),
                    elementwise_ops_since_reduction=result_lineage,
                )

            return wrapped
        return attr


xp = TaggerFramework()
