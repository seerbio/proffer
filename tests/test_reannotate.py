import polars as pl
import pytest

from proffer.reannotate import reannotate, _reannotate_with


@pytest.fixture
def kwargs():
    """
    Stub (for now) to parameterize test cases with various behaviors
    """
    return dict()


def test_reannotate_basic(real_dataset, fasta_bytes, kwargs):
    """
    Test reannotation of peptide sequences
    """

    result = reannotate(
        real_dataset,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
        **kwargs,
    )

    assert (
        result.explode("__protein_id")
        .filter(~pl.col("__protein_id").str.starts_with(">reann_"))
        .select(
            pl.len(),
        )
        .collect()
        .item()
        == 0
    ), "Some peptides were not reannotated!"
