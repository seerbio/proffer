import polars as pl
import pytest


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
def real_precursors_small(real_precursors) -> pl.LazyFrame:
    return real_precursors.limit(1024)
