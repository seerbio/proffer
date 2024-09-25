import logging
import numpy as np
import polars as pl
import pytest
from typing import Union

from proffer.graph import *

logger = logging.getLogger(__name__)


@pytest.fixture(
    params=[
        "real_precursors_tiny",
        "real_precursors_tiny_eager",
        "real_precursors_small",
        "real_precursors_small_eager",
    ],
)
def dataset(request) -> Union[pl.DataFrame, pl.LazyFrame]:
    return request.getfixturevalue(request.param)


def test_build_sparse_graph(dataset):
    """
    Check that `build_sparse_graph` behaves as expected with a variety of datasets.
    """
    mat, peps, prots = build_sparse_graph(dataset)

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


def assert_connected_component_invariants(n, pep_labels, prot_labels, mat):
    assert (
        len(pep_labels),
        len(prot_labels),
    ) == mat.shape, f"Unexpected label array sizes! Should be {mat.shape}! Was {(len(pep_labels), len(prot_labels))}"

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


def test_get_connected_components(dataset):
    """
    Test that `get_connected_components` behaves as expected with a variety of datasets.
    """
    mat, *_ = build_sparse_graph(dataset)
    n, pep_labels, prot_labels = get_connected_components(mat)

    assert_connected_component_invariants(n, pep_labels, prot_labels, mat)


@pytest.fixture(
    params=[
        "connected_component",
        "connected_component2",
    ]
)
def single_component(request):
    """
    A matrix with a single component.
    """
    tbl = request.getfixturevalue(request.param)
    mat, *_ = build_sparse_graph(tbl)

    return mat


def test_get_connected_components_single_comp(single_component):
    """
    Test that `get_connected_components` behaves as expected with a single-component graph.
    """
    n, pep_labels, prot_labels = get_connected_components(single_component)

    assert n == 1
    assert (len(pep_labels), len(prot_labels)) == single_component.shape
    np.testing.assert_array_equal(pep_labels, [0] * single_component.shape[0])
    np.testing.assert_array_equal(prot_labels, [0] * single_component.shape[1])

    assert_connected_component_invariants(
        n, pep_labels, prot_labels, single_component
    )


@pytest.fixture
def two_components(connected_component, connected_component2):
    """
    A matrix with two components.
    """
    mat, *_ = build_sparse_graph(
        # We can concat because the two components share no nodes
        pl.concat(
            [
                connected_component,
                connected_component2,
            ]
        )
    )

    return mat


def test_get_connected_components_2comp(two_components):
    """
    Test that `get_connected_components` behaves as expected with a single-component graph.
    """
    n, pep_labels, prot_labels = get_connected_components(two_components)

    assert n == 2

    assert_connected_component_invariants(
        n, pep_labels, prot_labels, two_components
    )


def test_iter_connected_components(dataset):
    """
    Test that `iter_connected_components` behaves as expected with a variety of datasets.
    """
    mat, *_ = build_sparse_graph(dataset)

    seen_peps = set()
    seen_prots = set()

    for submat, peps, prots in iter_connected_components(mat):
        seen_peps |= set(peps)
        seen_prots |= set(prots)

        # For each component, check that it's truly connected
        sub_peps = set(range(submat.shape[0]))
        sub_prots = set(range(submat.shape[1]))

        start = next(iter(sub_peps))
        dfs_inplace(submat, sub_peps, sub_prots, start)

        assert (
            not sub_prots and not sub_prots
        ), f"Component was not connected! Did not reach {sub_prots} {sub_prots} from {start}!"

    assert (
        len(seen_peps),
        len(seen_prots),
    ) == mat.shape, (
        "Did not visit all peptides / proteins with connected components!"
    )
