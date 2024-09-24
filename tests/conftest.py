import polars as pl
import pytest


@pytest.fixture
def real_precursors() -> pl.LazyFrame:
    return pl.read_parquet("data/precursors.parquet")
