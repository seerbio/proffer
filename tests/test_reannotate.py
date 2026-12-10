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

    def mock_reverse_seq(seq):
        """
        Reverse the entire string, but with parenthesized or bracketed substrings preserved.
        """
        res = []

        atom = []
        for c in seq:
            if c == "(" or c == "[":
                atom.append(c)
            elif c == ")" or c == "]":
                atom.append(c)
                res.append("".join(atom))
                atom = []
            elif atom:
                atom.append(c)
            else:
                res.append(c)

        return "".join(res[::-1])

    assert mock_reverse_seq("APEPTIC[+57]EK") == "KE[+57]CITPEPA"

    if not isinstance(real_dataset, pl.LazyFrame):
        real_dataset = real_dataset.lazy()

    dataset = real_dataset.with_columns(
        target=(pl.col("sequence").hash() % 3) == 0,
    ).with_columns(
        orig_sequence="sequence",
        sequence=pl.when("target")
        .then("sequence")
        .otherwise(
            # Reverse decoy sequence
            pl.col("sequence").map_elements(
                mock_reverse_seq, return_dtype=pl.String
            )
        ),
    )

    logging.debug(
        dataset.explode("proteins")
        .select(
            "sequence",
            "orig_sequence",
            "target",
            "proteins",
        )
        .collect()
    )

    n_tgts = dataset.filter(pl.col("target")).select(pl.len()).collect().item()
    n_decs = (
        dataset.filter(~pl.col("target")).select(pl.len()).collect().item()
    )

    result = reannotate(
        dataset,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
        target_column="target",
        reannotate_decoys=True,
        decoy_sequence_column="orig_sequence",
        decoy_accession_prefix="DECOY_",
    )

    logging.debug(
        result.explode("__protein_id")
        .select(
            "sequence",
            "orig_sequence",
            "__sequence",
            "target",
            "__protein_id",
        )
        .collect()
    )

    assert (
        result.filter(pl.col("target")).select(pl.len()).collect().item()
        == n_tgts
    ), "Number of target peptides changed!"
    assert (
        result.filter(~pl.col("target")).select(pl.len()).collect().item()
        == n_decs
    ), "Number of decoy peptides changed!"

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
            (sequence,),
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
            (sequence,),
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
            ("APEPTIDEK",),
            ("AMEMTIDEK",),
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


def test_reannotate_filter_termini():
    """
    Test reannotating a peptide with terminus filtering
    """

    fasta_bytes = b">prot1\nVATVSLPRAPEPTIDEKANOTHERPEPTIDER\n"

    peptides = pl.from_records(
        [
            ("VATVSLPR",),
            ("APEPTIDEK",),
            ("ANOTHER",),
            ("PEPTIDER",),
        ],
        orient="row",
        schema=("sequence",),
    )

    result = reannotate(
        peptides,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
        enzyme_patt=r"(?<=[KR])(?!P)",
    )

    assert set(
        result.select(pl.col("__protein_id").explode())
        .unique()
        .collect()
        .to_series()
    ) == {">prot1"}

    assert set(result.select("sequence").unique().collect().to_series()) == {
        "VATVSLPR",
        "APEPTIDEK",
    }


def test_reannotate_filter_termini_semi():
    """
    Test reannotating a peptide with terminus filtering
    """

    fasta_bytes = b">prot1\nVATVSLPRAPEPTIDEANOTHERPEPTIDER\n"

    peptides = pl.from_records(
        [
            ("VATVSLPR",),
            ("ANOTHER",),
            ("APEPTIDE",),
            ("PEPTIDER",),
        ],
        orient="row",
        schema=("sequence",),
    )

    result = reannotate(
        peptides,
        peptide_column="sequence",
        fasta_bytes=fasta_bytes,
        enzyme_patt=r"(?<=[KR])(?!P)",
        require_termini=1,
    )

    assert set(
        result.select(pl.col("__protein_id").explode())
        .unique()
        .collect()
        .to_series()
    ) == {">prot1"}

    assert set(result.select("sequence").unique().collect().to_series()) == {
        "VATVSLPR",
        "APEPTIDE",
        "PEPTIDER",
    }
