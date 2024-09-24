import polars as pl
import pytest

from proffer.graph import *


@pytest.fixture(
    params=[
        "real_precursors_tiny",
        "real_precursors_small",
    ],
)
def dataset(request) -> pl.LazyFrame:
    return request.getfixturevalue(request.param)


def test_build_sparse_graph_invariants(dataset):
    """
    Check that `build_sparse_graph` behaves as expected with a variety of datasets.
    """
    mat, peps, prots = build_sparse_graph(dataset)

    n_peps = len(peps)
    n_prots = len(prots)

    assert mat.shape == (
        n_peps,
        n_prots,
    ), f"Unexpected shape {mat.shape}; should be ({n_peps, n_prots})"

    assert (
        n_peps == dataset.select(pl.len()).collect().item()
    ), "Number of peptides disagrees!"
    assert (
        n_prots
        == dataset.select(pl.col("proteins").explode().n_unique())
        .collect()
        .item()
    ), "Number of proteins disagrees!"

    assert set(peps) == set(
        dataset.select("sequence").unique().collect().to_series()
    )
    assert set(prots) == set(
        dataset.select(pl.col("proteins").explode())
        .unique()
        .collect()
        .to_series()
    )
