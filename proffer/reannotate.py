import logging
from pathlib import Path as _Path
from typing import List, Optional, Union, Tuple, Iterable

import fsspec
import polars as pl

from preppers import annotate_fasta_bytes

_logger = logging.getLogger(__name__)


def reannotate(
    peptides_table: Union[pl.DataFrame, pl.LazyFrame],
    peptide_column: Union[str, pl.Expr],
    fasta_uri: Optional[str] = None,
    fasta_bytes: Optional[bytes] = None,
) -> pl.LazyFrame:
    """
    Reannotate the peptides table with annotations from a FASTA file, read from a URI or bytes.

    The `peptide_column` MUST contain peptide sequences! These can contain embedded modification
    strings in parentheses (``()``) or square brackets (``[]``), and terminal information (leading/trailing
    residue (or ``-``) separated by a dot (``.``)), which will be removed before inference.

    Arguments
    ---------
    peptides_table : Union[pl.DataFrame, pl.LazyFrame]
        The table containing peptide sequences.
    peptide_column : str | pl.Expr
        The column name containing peptide sequences.
    fasta_uri : Optional[str]
        The URI of the FASTA file.
    fasta_bytes : Optional[bytes]
        The bytes of the FASTA file.

    Returns
    -------

    out : pl.LazyFrame
        The reannotated peptides table

    Raises
    ------
    ValueError
        If neither fasta_uri nor fasta_bytes is provided.
    """
    peptides, sequence_expr = get_sequences(peptides_table, peptide_column)

    if fasta_uri is not None:
        try:
            with fsspec.open(fasta_uri, "rb") as f:
                fasta_bytes = f.read()
        except:
            _logger.warning(
                "Unable to read FASTA from %s with fsspec",
                fasta_uri,
                exc_info=True,
            )
            _logger.warning("Falling back to read local FASTA…")

            fasta_bytes = _Path(fasta_uri).read_bytes()

    if fasta_bytes is not None:
        annotations = annotate_fasta_bytes(peptides, fasta_bytes)
    else:
        raise ValueError(
            "You must specify a fasta_uri or fasta_bytes when reannotate=True!"
        )

    return _reannotate_with(
        peptides_table.with_columns(
            __sequence=sequence_expr,
        ),
        "__sequence",
        annotations,
    )


def get_sequences(
    peptides_table: Union[pl.DataFrame, pl.LazyFrame],
    peptide_column: Union[str, pl.Expr],
) -> Tuple[List[str], pl.Expr]:
    """
    Extract unique peptide sequences from the peptides table.

    Arguments
    ---------
    peptides_table : Union[pl.DataFrame, pl.LazyFrame]
        The table containing peptide sequences.
    peptide_column : str | pl.Expr
        The column name containing peptide sequences.

    Returns
    -------
    peptides : List[str]
        A list of unique peptide sequences.
    sequence_expr : pl.Expr
        An ``Expr`` that gives the peptide sequences.
    """
    sequence_expr = (
        peptide_column
        if isinstance(peptide_column, pl.Expr)
        else pl.col(peptide_column)
    ).str.replace_all(
        r"\([^\(\)]*\)|\[[^\[\]]*\]]|^.\.|\..$", "", literal=False
    )

    peptides = peptides_table
    if isinstance(peptides, pl.DataFrame):
        peptides = peptides.lazy()

    peptides = (
        peptides.select(sequence_expr).unique().collect().to_series().to_list()
    )

    return peptides, sequence_expr


def _reannotate_with(
    peptides_table: Union[pl.DataFrame, pl.LazyFrame],
    sequence_column: str,
    annotations: Tuple[Iterable[Tuple[str, int]], Iterable],
) -> pl.LazyFrame:
    """
    Reannotate the peptides table with the provided annotations.

    Args:
        peptides_table : Union[pl.DataFrame, pl.LazyFrame]
            The table containing peptide sequences.
        peptide_column : str
            The column name containing peptide sequences.
        annotations : dict
            The annotations to apply to the peptides table.

    Returns:
        pl.DataFrame: The reannotated peptides table.
    """
    peptides = (
        peptides_table.lazy()
        if isinstance(peptides_table, pl.DataFrame)
        else peptides_table
    )

    assert len(annotations[0]) > 0, "No annoated peptides! Check your dataset!"
    assert len(annotations[1]) > 0, "No annotated proteins! Check your FASTA!"

    pep_ids_df = pl.from_records(
        annotations[0],
        orient="row",
        schema=(sequence_column, "__peptide_id"),
    )

    annotations_df = (
        pl.from_records(
            [(p.header, pep) for p in annotations[1] for pep in p.peptides],
            orient="row",
            schema=[("__protein_id", pl.String), ("__peptide_id", pl.Int64)],
        )
        .group_by("__peptide_id")
        .agg("__protein_id")
    )

    assert (
        len(annotations_df) > 0
    ), "No annotated edges! Did you provide the correct FASTA?"

    result = (
        peptides.join(
            pep_ids_df.lazy(),
            on=sequence_column,
            how="left",
            validate="m:1",  # join keys should be unique in pep_ids_df
        )
        .join(
            annotations_df.lazy(),
            on="__peptide_id",
            how="inner",  # TODO: WARNING WHEN PEPTIDES ARE DROPPED
            validate="m:1",  # join keys should be unique in annotations_df
        )
        .with_columns(
            __protein_id=pl.coalesce("__protein_id", pl.lit([])),
        )
    )

    return result
