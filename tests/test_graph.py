import polars as pl
import pytest
from typing import Union

from proffer.graph import *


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


def test_build_sparse_graph_invariants(dataset):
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
    # using the CSC data structure.
    assert len(edges) == len(mat.data)
    for j in range(n_prots):
        for k in range(mat.indptr[j], mat.indptr[j + 1]):
            # k is an index in the data/indices arrays
            assert mat.data[k] == True
            assert (peps[mat.indices[k]], prots[j]) in edges
