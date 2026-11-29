from saps.benchmark import SNAPGenerator, Benchmark


class DiBELLA2dSNAPGenerator(SNAPGenerator):
    """Placeholder SNAP generator for the diBELLA2d benchmark.

    The full diBELLA2d dataset generation is not yet implemented.
    This class provides the minimal interface required for the benchmark
    discovery machinery to succeed without raising import errors.
    """

    def __init__(self):
        super().__init__()
        # The framework expects a ``datasets`` attribute.  An empty list is
        # sufficient for import-time validation; concrete datasets can be
        # added later when the benchmark is fully implemented.
        self.datasets = []


class DiBELLA2dBenchmark(Benchmark):
    """Placeholder benchmark for diBELLA2d.

    The actual algorithmic implementation is pending.  The ``benchmark``
    method raises ``NotImplementedError`` to make the missing functionality
    explicit while still allowing the module to be imported and the class
    to be instantiated.
    """

    def __init__(self):
        super().__init__()

    def benchmark(self, xp, meta, *args, **kwargs):
        raise NotImplementedError(
            "diBELLA2d benchmark is not yet implemented. "
            "Refer to issue #24 for implementation details."
        )