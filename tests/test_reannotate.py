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


@pytest.mark.parametrize(
    "sequence",
    [
        "APEPTIC(UniMod:4)EK",
        "APEPTIC(Carbamidomethyl)EK",
        # "APEPTIC(Carbamidomethyl (C))EK",  # Note: it's not possible (in general) to handle nested parens with regex!!
        "APEPTIC[57]EK",
        "APEPTIC[+57]EK",
        "APEPTIC[57.021464]EK",
        "APEPTIC[+57.021464]EK",
    ],
)
def test_reannotate_mods(sequence, kwargs):
    """
    Test reannotating a peptide with modifications in the sequence
    """

    fasta_bytes = b">prot1\nAPEPTICEKANOTHER\n"

    peptides = pl.from_records(
        [
            (sequence),
        ],
        orient="row",
        schema=("sequence",),
    )

    result = reannotate(
        peptides, peptide_column="sequence", fasta_bytes=fasta_bytes, **kwargs
    )

    assert set(
        result.select(pl.col("__protein_id").explode())
        .unique()
        .collect()
        .to_series()
        .to_list()
    ) == {">prot1"}

    assert set(
        result.select("sequence").unique().collect().to_series().to_list()
    ) == {sequence}
    assert set(
        result.select("__sequence").unique().collect().to_series().to_list()
    ) == {"APEPTICEK"}


def test_reannotate_noexist(kwargs):
    """
    Test reannotating a peptide that's not in the FASTA
    """

    fasta_bytes = b">prot1\nAPEPTIDEKANOTHER"

    peptides = pl.from_records(
        [
            ("APEPTIDEK"),
            ("AMEMTIDEK"),
        ],
        orient="row",
        schema=("sequence",),
    )

    result = reannotate(
        peptides, peptide_column="sequence", fasta_bytes=fasta_bytes, **kwargs
    )

    # We should match the protein...
    assert set(
        result.select(pl.col("__protein_id").explode())
        .unique()
        .collect()
        .to_series()
        .to_list()
    ) == {">prot1"}

    # ...but only _one_ of the peptides
    assert set(
        result.select("sequence").unique().collect().to_series().to_list()
    ) == {"APEPTIDEK"}
