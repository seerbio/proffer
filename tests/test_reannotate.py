import logging

import polars as pl
import pytest

from proffer.reannotate import reannotate


def test_reannotate_basic(real_dataset, fasta_bytes):
    """
    Test reannotation of peptide sequences
    """

    result = reannotate(
        real_dataset,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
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


def test_no_reannotate_decoys(real_dataset, fasta_bytes):
    """
    Test reannotation of peptide sequences
    """
    dataset = real_dataset.with_columns(
        target=(pl.col("sequence").hash() % 3) == 0,
    )

    result = reannotate(
        dataset,
        peptide_column="sequence",
        protein_column="proteins",
        fasta_bytes=fasta_bytes,
        reannotate_decoys=False,
        target_column="target",
    )

    assert (
        result.explode("__protein_id")
        .filter(
            pl.col("target"),
            ~pl.col("__protein_id").str.starts_with(">reann_"),
        )
        .select(
            pl.len(),
        )
        .collect()
        .item()
        == 0
    ), "Some target peptides were not reannotated!"

    assert (
        result.explode("__protein_id")
        .filter(
            ~pl.col("target"),
            pl.col("__protein_id").str.starts_with(">reann_"),
        )
        .select(
            pl.len(),
        )
        .collect()
        .item()
        == 0
    ), "Some decoy peptides were reannotated!"


def test_reannotate_decoys_prefix(real_dataset, fasta_bytes):
    """
    Test reannotation of peptide sequences
    """
    dataset = real_dataset.with_columns(
        target=(pl.col("sequence").hash() % 3) == 0,
    )

    result = reannotate(
        dataset,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
        target_column="target",
        reannotate_decoys=True,
        decoy_sequence_column="sequence",
        decoy_accession_prefix="DECOY_",
    )

    logging.debug(
        result.explode("__protein_id")
        .select(
            "sequence",
            "__sequence",
            "target",
            "__protein_id",
        )
        .collect()
    )

    assert (
        result.explode("__protein_id")
        .filter(
            pl.col("target"),
            ~pl.col("__protein_id").str.starts_with(">reann_"),
        )
        .select(
            pl.len(),
        )
        .collect()
        .item()
        == 0
    ), "Some target peptides were not reannotated!"

    assert (
        result.explode("__protein_id")
        .filter(
            ~pl.col("target"),
            ~pl.col("__protein_id").str.starts_with(">DECOY_reann_"),
        )
        .select(
            pl.len(),
        )
        .collect()
        .item()
        == 0
    ), "Some decoy peptides were reannotated with incorrect prefix!"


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
def test_reannotate_mods(sequence):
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
        peptides,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
    )

    assert set(
        result.select(pl.col("__protein_id").explode())
        .unique()
        .collect()
        .to_series()
    ) == {">prot1"}

    assert set(result.select("sequence").unique().collect().to_series()) == {
        sequence
    }
    assert set(result.select("__sequence").unique().collect().to_series()) == {
        "APEPTICEK"
    }


@pytest.mark.parametrize(
    "sequence",
    [
        "-.APEPTICEK.-",
        "K.ANOTHER.$",
        "^.ANOTHER.P",
    ],
)
def test_reannotate_termini(sequence):
    """
    Test reannotating a peptide with Percolator-encoded termini in their sequence strings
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
        peptides,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
    )

    assert set(
        result.select(pl.col("__protein_id").explode())
        .unique()
        .collect()
        .to_series()
    ) == {">prot1"}

    assert set(result.select("sequence").unique().collect().to_series()) == {
        sequence
    }
    assert all(
        s in {"APEPTICEK", "ANOTHER"}
        for s in result.select("__sequence").unique().collect().to_series()
    )


def test_reannotate_noexist():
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
        peptides,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
    )

    # We should match the protein...
    assert set(
        result.select(pl.col("__protein_id").explode())
        .unique()
        .collect()
        .to_series()
    ) == {">prot1"}

    # ...but only _one_ of the peptides
    assert set(result.select("sequence").unique().collect().to_series()) == {
        "APEPTIDEK"
    }


def test_reannotate_missing_fasta(real_dataset):
    with pytest.raises(ValueError):
        reannotate(
            real_dataset,
            peptide_column="sequence",
        )


@pytest.fixture(
    params=[
        dict(reannotate_decoys=False),  # target_column is required
        dict(
            reannotate_decoys=True, decoy_sequence_column="sequence"
        ),  # decoy_accession_prefix is required # TODO
        dict(
            reannotate_decoys=True,
            decoy_sequence_column="sequence",
            decoy_accession_prefix="DECOY_",
        ),  # target_column is required
    ]
)
def invalid_reannotate_kwargs(request):
    """
    Fixture providing multiple invalid sets of reannotate kwargs.

    Using a fixture instead of a parametrized test to permit future
    test cases to use these parameter sets to ensure errors are
    properly surfaced by higher-level functions.
    """
    return request.param


def test_reannotate_invalid_kwargs(
    real_dataset, fasta_bytes, invalid_reannotate_kwargs
):
    with pytest.raises(ValueError):
        reannotate(
            real_dataset,
            peptide_column="sequence",
            fasta_bytes=fasta_bytes,
            **invalid_reannotate_kwargs,
        )
