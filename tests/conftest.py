from typing import Union

import polars as pl
import pytest


@pytest.fixture(params=["csc", "csr", "coo"])
def sparray_fmt(request):
    return request.param


@pytest.fixture(
    params=[
        "real_precursors_tiny",
        "real_precursors_tiny_eager",
        "real_precursors_small",
        "real_precursors_small_eager",
        "connected_component",
        "connected_component2",
        "two_components",
        "fully_connected",
    ],
)
def dataset(request) -> Union[pl.DataFrame, pl.LazyFrame]:
    return request.getfixturevalue(request.param)


@pytest.fixture
def real_precursors() -> pl.LazyFrame:
    return pl.scan_parquet("data/precursors.parquet").select(
        sequence=pl.concat_str(
            "PeptideStringWithMods",
            pl.lit("+"),
            "Charge",
        ),
        proteins="proteins",
    )


@pytest.fixture
def real_precursors_tiny(real_precursors) -> pl.LazyFrame:
    return real_precursors.limit(128)


@pytest.fixture
def real_precursors_tiny_eager(real_precursors_tiny) -> pl.DataFrame:
    return real_precursors_tiny.collect()


@pytest.fixture
def real_precursors_small(real_precursors) -> pl.LazyFrame:
    return real_precursors.limit(1024)


@pytest.fixture
def real_precursors_small_eager(real_precursors_small) -> pl.DataFrame:
    return real_precursors_small.collect()


@pytest.fixture(
    params=[
        "connected_component",
        "connected_component2",
        "fully_connected",
    ]
)
def connected_component(request):
    """
    A matrix with a single component.
    """
    return request.getfixturevalue(request.param)


@pytest.fixture
def connected_component() -> pl.DataFrame:
    """
    A simple single-component graph.
    """
    return pl.from_records(
        [
            ("APEPTIDEK", list("AB")),
            ("APEPTLDEK", list("B")),
            ("APEPTIDER", list("A")),
        ],
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def connected_component2() -> pl.DataFrame:
    """
    A simple single-component graph. Guaranteed to share no nodes with `connected_component`.
    """
    return pl.from_records(
        [
            ("VATVSLPR", list("C")),
            ("VATVSIPR", list("D")),
            ("BARBAK", list("C")),
            ("BARBAR", list("CD")),
        ],
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def fully_connected(connected_component) -> pl.DataFrame:
    """
    A simple fully-connected graph. Guaranteed to share no nodes with `connected_component` or `connected_component2`.
    """
    peps = [
        "FIZZBUZZ",
        "FIZZBAZ",
        "BAZFIZZ",
        "BAZFUZZ",
    ]
    prots = list("EFGH")

    return pl.from_records(
        [(pep, prots) for pep in peps],
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def two_components(connected_component, connected_component2) -> pl.DataFrame:
    """
    A matrix with two components.
    """
    # We can concat because the two components share no nodes
    return pl.concat(
        [
            connected_component,
            connected_component2,
        ]
    )
