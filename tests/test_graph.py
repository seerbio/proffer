import logging
import numpy as np
import polars as pl
import pytest
from typing import Union

from scipy.sparse import csc_array, csr_array, sparray

from proffer.graph import *

logger = logging.getLogger(__name__)


@pytest.mark.parametrize("copy", [False, True])
def test_to_canonical_copy(copy):
    mat = csr_array(([0, 1, 2, 1], [1, 0, 0, 1], [0, 3, 4]), shape=(2, 2))
    original = mat.copy()

    result = to_canonical(mat, form="csr", copy=copy)

    assert result.has_canonical_format
    assert result.nnz == 2
    np.testing.assert_array_equal(result.toarray(), [[3, 0], [0, 1]])
    if copy:
        assert result is not mat
        np.testing.assert_array_equal(mat.data, original.data)
        np.testing.assert_array_equal(mat.indices, original.indices)
        np.testing.assert_array_equal(mat.indptr, original.indptr)
    else:
        assert result is mat


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(peptide_column=pl.col("sequence")),
        dict(protein_column=pl.col("proteins")),
    ],
)
def test_edges_to_peptides(kwargs):
    """
    Test that an edgelist can be converted to a peptides table.
    """
    edges = [
        ("APEPTIDEK", "A"),
        ("APEPTIDEK", "B"),
        ("APEPTLDEK", "A"),
        ("APEPTLDEK", "C"),
    ]

    res = edges_to_peptides(
        pl.from_records(
            edges,
            orient="row",
            schema=("sequence", "proteins"),
        ),
        **kwargs,
    )

    assert dict(res.collect_schema()) == {
        "sequence": pl.String,
        "proteins": pl.List(pl.String),
    }
    assert res.select(pl.len()).collect().item() == len(
        set(p for p, _ in edges)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(peptide_column=pl.col("sequence")),
        dict(protein_column=pl.col("proteins")),
    ],
)
def test_build_sparse_graph(dataset, kwargs):
    """
    Check that `build_sparse_graph` behaves as expected with a variety of datasets.
    """
    dataset = dataset.unique(subset=["sequence"], keep="first")

    mat, peps, prots = build_sparse_graph(dataset, **kwargs)

    n_peps = len(peps)
    n_prots = len(prots)

    if isinstance(dataset, pl.LazyFrame):
        dataset = dataset.collect()

    assert mat.shape == (
        n_peps,
        n_prots,
    ), f"Unexpected shape {mat.shape}; should be ({n_peps, n_prots})"

    assert (
        n_peps == dataset.select(pl.len()).item()
    ), "Number of peptides disagrees!"
    assert (
        n_prots
        == dataset.select(pl.col("proteins").explode().n_unique()).item()
    ), "Number of proteins disagrees!"

    assert set(peps) == set(dataset.select("sequence").unique().to_series())
    assert set(prots) == set(
        dataset.select(pl.col("proteins").explode()).unique().to_series()
    )

    # Check that the returned matrix is canonical
    assert (
        mat.has_canonical_format
    ), "build_sparse_graph returned non-canonical matrix!"

    # Check every edge
    edges = set(
        dataset.explode("proteins")
        .select(
            "sequence",
            "proteins",
        )
        .iter_rows()
    )

    # Iterate over matrix entries
    # Warning: slow!
    # for i in range(n_peps):
    #     for j in range(n_prots):
    #         assert mat[i, j] == ((peps[i], prots[j]) in edges)

    # Instead of iterating over the whole matrix, assert that the nonzero elements match
    # using the CSR data structure.
    assert len(edges) == len(mat.data)
    for i in range(n_peps):
        for k in range(mat.indptr[i], mat.indptr[i + 1]):
            # k is an index in the data/indices arrays
            assert mat.data[k] == True
            assert (peps[i], prots[mat.indices[k]]) in edges


def assert_connected_component_invariants(
    n, pep_labels, prot_labels, mat: sparray
):
    assert (
        len(pep_labels),
        len(prot_labels),
    ) == mat.shape, f"Unexpected label array sizes! Should be {mat.shape}! Was {(len(pep_labels), len(prot_labels))}"

    # Check that we don't have duplicated or zero entries in the component matrix
    assert mat.format in {"csr", "csc"}, "Unexpected format for submatrix!"

    # Update type hint
    mat: Union[csc_array, csr_array]

    assert (
        mat.data.dtype == bool
    ), f"Submatrix has unexpected data type {mat.data.dtype}"

    assert mat.has_canonical_format, "Submatrix is not in canonical format!"

    assert set(pep_labels) == set(
        range(0, n)
    ), "Some components lack peptides, or some peptides have invalid labels!"
    assert set(prot_labels) == set(
        range(0, n)
    ), "Some components lack proteins, or some proteins have invalid labels!"

    # For each component, check that it's truly connected
    for c in range(0, n):
        pep_mask = pep_labels == c
        c_peps = set(pep_mask.nonzero()[0])

        prot_mask = prot_labels == c
        c_prots = set(prot_mask.nonzero()[0])

        start = next(iter(c_peps))
        dfs_inplace(mat, c_peps, c_prots, start)

        assert (
            not c_peps and not c_prots
        ), f"Component {c} was not connected! Did not reach {c_peps} {c_prots} from {start}!"


def dfs_inplace(mat, c_peps, c_prots, pep):
    """
    Recursive depth-first search, modifying in place.
    """
    # Mark the peptide as visited
    c_peps -= {pep}

    # Pick a protein
    for prot in c_prots:
        if mat[pep, prot]:
            break
    else:
        # We didn't break, there are no unvisted prots for this peptide
        return

    # Mark the protein as visited
    c_prots -= {prot}

    # Now recurse
    for nxt in mat[:, [prot]].nonzero()[0]:
        dfs_inplace(mat, c_peps, c_prots, nxt)


@pytest.fixture(params=["csc", "csr", None])
def iter_form(request):
    return request.param


def test_get_connected_components(dataset, iter_form):
    """
    Test that `get_connected_components` behaves as expected with a variety of datasets.
    """
    mat, *_ = build_sparse_graph(dataset)
    assert (
        mat.has_canonical_format
    ), "build_sparse_graph returned non-canonical matrix!"

    if iter_form is not None:
        mat = to_canonical(mat, form=iter_form)

    n, pep_labels, prot_labels = get_connected_components(mat)

    assert_connected_component_invariants(n, pep_labels, prot_labels, mat)


def test_get_connected_components_single_comp(connected_component, iter_form):
    """
    Test that `get_connected_components` behaves as expected with a single-component graph.
    """
    mat, *_ = build_sparse_graph(connected_component)
    assert (
        mat.has_canonical_format
    ), "build_sparse_graph returned non-canonical matrix!"

    if iter_form is not None:
        mat = to_canonical(mat, form=iter_form)

    n, pep_labels, prot_labels = get_connected_components(mat)

    assert n == 1
    assert (len(pep_labels), len(prot_labels)) == mat.shape
    np.testing.assert_array_equal(pep_labels, [0] * mat.shape[0])
    np.testing.assert_array_equal(prot_labels, [0] * mat.shape[1])

    assert_connected_component_invariants(n, pep_labels, prot_labels, mat)


def test_get_connected_components_2comp(two_components, iter_form):
    """
    Test that `get_connected_components` behaves as expected with a single-component graph.
    """
    mat, *_ = build_sparse_graph(two_components)
    assert (
        mat.has_canonical_format
    ), "build_sparse_graph returned non-canonical matrix!"

    if iter_form is not None:
        mat = to_canonical(mat, form=iter_form)

    n, pep_labels, prot_labels = get_connected_components(mat)

    assert n == 2

    assert_connected_component_invariants(n, pep_labels, prot_labels, mat)


def test_iter_connected_components(dataset, iter_form):
    """
    Test that `iter_connected_components` behaves as expected with a variety of datasets.
    """
    mat, *_ = build_sparse_graph(dataset)
    assert (
        mat.has_canonical_format
    ), "build_sparse_graph returned non-canonical matrix!"

    if iter_form is not None:
        mat = to_canonical(mat, form=iter_form)

    seen_peps = set()
    seen_prots = set()

    for submat, peps, prots in iter_connected_components(mat):
        seen_peps |= set(peps)
        seen_prots |= set(prots)

        # For each component, check that it's truly connected
        assert_connected_component_invariants(
            1, np.zeros(len(peps)), np.zeros(len(prots)), submat
        )

    assert (
        len(seen_peps),
        len(seen_prots),
    ) == mat.shape, (
        "Did not visit all peptides / proteins with connected components!"
    )


def test_benchmark_edges_to_peptides(benchmark, benchmark_mock_edges):
    def do_convert(tbl):
        _tbl = edges_to_peptides(tbl)

        # Ensure we process the lazy result
        return _tbl.collect()

    benchmark(do_convert, benchmark_mock_edges)


def _edges_to_peptides_dict(
    edges_table: Union[pl.DataFrame, pl.LazyFrame],
    peptide_column: Union[str, pl.Expr] = "sequence",
    protein_column: Union[str, pl.Expr] = "proteins",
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
