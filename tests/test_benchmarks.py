import logging
from random import sample, gauss

import pytest
import polars as pl

from proffer.graph import (
    build_sparse_graph,
    edges_to_peptides,
    _edges_to_peptides_dict,
)

logger = logging.getLogger(__name__)


@pytest.fixture(params=[100 * int(2**i) for i in range(7)])
def benchmark_mock_edges(request) -> pl.DataFrame:
    n_peps = request.param
    n_prots = int(n_peps / 2)

    # Generate graph
    peps = list(
        map(
            lambda i: chr(ord("A") + i),
            range(n_peps),
        )
    )

    edges = []
    for i in range(n_prots):
        prot = f"prot{i}"
        edges += [
            (pep, prot) for pep in sample(peps, int(max(1, 2 ** gauss(4, 1))))
        ]

    logger.info(
        "Generated %d mock edges (n_peps=%d, n_prots=%d)}",
        len(edges),
        n_peps,
        n_prots,
    )

    return pl.from_records(
        edges,
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def benchmark_mock_tbl(benchmark_mock_edges) -> pl.LazyFrame:
    return edges_to_peptides(benchmark_mock_edges)


def test_benchmark_edges_to_peptides(benchmark, benchmark_mock_edges):
    def do_convert(tbl):
        _tbl = edges_to_peptides(tbl)

        # Ensure we process the lazy result
        return _tbl.collect()

    benchmark(do_convert, benchmark_mock_edges)


def test_benchmark_edges_to_peptides_dict(benchmark, benchmark_mock_edges):
    benchmark(_edges_to_peptides_dict, benchmark_mock_edges)


def test_benchmark_build_sparse_graph(benchmark, benchmark_mock_tbl):
    """
    Benchmark constructing a sparse matrix.
    """
    benchmark(build_sparse_graph, benchmark_mock_tbl)
