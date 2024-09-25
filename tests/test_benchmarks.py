import logging
from random import sample, gauss
from typing import Union as _Union

import numpy as np
import pytest
import polars as pl

from proffer.graph import *
from proffer.infer import *

logger = logging.getLogger(__name__)


@pytest.fixture(params=[1_000 * int(2**i) for i in range(7)])
def benchmark_real_precursors(request, real_precursors) -> pl.LazyFrame:
    n_precs = request.param

    return real_precursors.select(
        "sequence",
        "proteins",
    ).limit(n_precs)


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
            (pep, prot)
            for pep in sample(
                peps, int(max(1, min(2 ** gauss(4, 1), len(peps))))
            )
        ]

    logger.info(
        "Generated %d mock edges (n_peps=%d, n_prots=%d)}",
        len(edges),
        n_peps,
        n_prots,
    )

    return pl.from_records(
        edges,
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def benchmark_mock_peptides(benchmark_mock_edges) -> pl.LazyFrame:
    return edges_to_peptides(benchmark_mock_edges)


def test_benchmark_edges_to_peptides(benchmark, benchmark_mock_edges):
    def do_convert(tbl):
        _tbl = edges_to_peptides(tbl)

        # Ensure we process the lazy result
        return _tbl.collect()

    benchmark(do_convert, benchmark_mock_edges)


def _edges_to_peptides_dict(
    edges_table: _Union[pl.DataFrame, pl.LazyFrame],
    peptide_column: _Union[str, pl.Expr] = "sequence",
    protein_column: _Union[str, pl.Expr] = "proteins",
) -> pl.DataFrame:
    """
    Reference implementation for benchmarking.

    Convert a table with a row per peptide-protein edge into a table with a row per peptide,
    suitable for use by `build_sparse_graph`.

    Parameters
    ----------
    edges_table: A table with a single row per edge.
    peptide_column: a column name or `Expr` whose value is the unique identifier of the peptide
    protein_column: a column name or `Expr` whose value is the unique identifier of the protein

    Returns
    -------
    `polars.DataFrame`
    """
    if isinstance(edges_table, pl.DataFrame):
        _tbl = edges_table
    else:
        _tbl = edges_table.collect()

    _tbl = _tbl.select(peptide_column, protein_column)

    d = {}

    for pep, prot in _tbl.rows():
        d.setdefault(pep, set()).add(prot)

    return pl.from_records(
        list(map(lambda p: (p[0], list(p[1])), d.items())),
        orient="row",
        schema=[
            (_tbl.columns[0], _tbl.schema[_tbl.columns[0]]),
            (_tbl.columns[1], pl.List(_tbl.schema[_tbl.columns[1]])),
        ],
    )


@pytest.mark.skip
def test_benchmark_edges_to_peptides_dict_mock(
    benchmark, benchmark_mock_edges
):
    benchmark(_edges_to_peptides_dict, benchmark_mock_edges)


def test_benchmark_build_sparse_graph_mock(benchmark, benchmark_mock_peptides):
    """
    Benchmark constructing a sparse matrix.
    """
    benchmark(build_sparse_graph, benchmark_mock_peptides)


def test_benchmark_build_sparse_graph_real(
    benchmark, benchmark_real_precursors
):
    """
    Benchmark constructing a sparse matrix.
    """
    benchmark(build_sparse_graph, benchmark_real_precursors)


def test_benchmark_get_connected_components_mock(
    benchmark, benchmark_mock_peptides, sparray_fmt
):
    """
    Benchmark computing connected components.
    """
    mat, _, _ = build_sparse_graph(benchmark_mock_peptides)
    mat = to_canonical(mat, sparray_fmt)

    result = benchmark(get_connected_components, mat)

    logger.info("Found %d connected components", result[0])


def test_benchmark_get_connected_components_real(
    benchmark, benchmark_real_precursors, sparray_fmt
):
    """
    Benchmark computing connected components.
    """
    mat, _, _ = build_sparse_graph(benchmark_real_precursors)
    mat = to_canonical(mat, sparray_fmt)

    result = benchmark(get_connected_components, mat)

    logger.info("Found %d connected components", result[0])


def test_benchmark_infer_sparse_matrix_mock(
    benchmark, benchmark_mock_peptides, sparray_fmt
):
    """
    Benchmark running inference on a sparse matrix.
    """
    if sparray_fmt in {"coo", "lil", "dok"}:
        pytest.skip(f"Unsupported sparray format: {sparray_fmt}")

    mat, _, _ = build_sparse_graph(benchmark_mock_peptides)
    mat = to_canonical(mat, sparray_fmt)

    result = benchmark(infer_sparse_graph, mat)


def test_benchmark_infer_sparse_matrix_real(
    benchmark, benchmark_real_precursors, sparray_fmt
):
    """
    Benchmark running inference on a sparse matrix.
    """
    if sparray_fmt in {"coo", "lil", "dok"}:
        pytest.skip(f"Unsupported sparray format: {sparray_fmt}")

    mat, _, _ = build_sparse_graph(benchmark_real_precursors)
    mat = to_canonical(mat, sparray_fmt)

    result = benchmark(infer_sparse_graph, mat)
