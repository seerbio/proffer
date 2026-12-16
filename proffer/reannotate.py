import logging
from pathlib import Path as _Path
from typing import List, Optional, Union, Tuple, Iterable

import fsspec
import polars as pl

from preppers import annotate_fasta_bytes

_logger = logging.getLogger(__name__)
_FASTA_BYTES_CACHE: dict[str, bytes] = {}


def reannotate(
    peptides_table: Union[pl.DataFrame, pl.LazyFrame],
    peptide_column: Union[str, pl.Expr],
    *_,
    protein_column: Union[str, pl.Expr] = None,
    fasta_uri: Optional[str] = None,
    fasta_bytes: Optional[bytes] = None,
    reannotate_decoys: bool = True,
    target_column: Union[str, pl.Expr] = None,
    decoy_sequence_column: Union[str, pl.Expr] = None,
    decoy_accession_prefix: Optional[str] = None,
    enzyme_patt: Optional[str] = None,
    require_termini: Optional[int] = None,
) -> pl.LazyFrame:
    """
    Reannotate the peptides table with annotations from a FASTA file, read from a URI or bytes.

    The `peptide_column` MUST contain peptide sequences! These can contain embedded modification
    strings in parentheses (``()``) or square brackets (``[]``), and terminal information (leading/trailing
    residue (or ``-``) separated by a dot (``.``)), which will be removed before inference.

    Any unannotated peptides will be dropped from the resulting frame.

    Arguments
    ---------
    peptides_table : Union[pl.DataFrame, pl.LazyFrame]
        The table containing peptide sequences.
    peptide_column : str | pl.Expr
        The column name containing peptide sequences.
    protein_column : str | pl.Expr, optional
        The column name or ``Expr`` giving protein accessions for each peptide.

        Required only if ``reannotate_decoys`` is false.
    fasta_uri : Optional[str]
        The URI of the FASTA file.
    fasta_bytes : Optional[bytes]
        The bytes of the FASTA file. Ignored if `fasta_uri` is given.
    reannotate_decoys : bool (optional)
        If ``True`` perform reannotation for all peptides. Otherwise, only target peptides will be reannotated,
        and decoy peptides will be included with their original annotations.

        Default: ``True``
    target_column : str | pl.Expr (optional)
        The name of a column or an expression the specifies if a peptide is a decoy.

        Required if ``reannotate_decoys == False``
    decoy_sequence_column : str | pl.Expr (optional)
        The name of a column or an expression that specifies the sequence to be used for decoy peptides.
        This allows reannotation of decoys using their corresponding target sequence, if this information is available;
        this allows reannotation of decoys using a FASTA containing only target sequence.

        After reannotation using this sequence, protein identifiers associated with decoys will be
        prefixed with ``decoy_accession_prefix``.

        Ignored if ``reannotate_decoys == False``
    decoy_accession_prefix : str (optional)
        A prefix that will be prepended to annotations of decoys.

        Required if ``reannotate_decoys == True`` and ``decoy_sequence_column`` is provided, otherwise ignored.
    enzyme_patt: str
        A RegEx string that will give a zero-width match at enzymatic cleavages (optional).

        Examples:
        - Strict Trypsin: ``r"(?<=[KR])(?!P)"``
        - Trypsin(/P): ``r"(?<=[KR])"``
        - Strict Trypsin, allowing N-term met. excision: ``r"(?<=[KR])(?!P)|(?<=^M)"``
    require_termini: int
        An integer in ``[0, 2]``, defining the required number of enzymatic matches for a peptide-
        protein connection to be reported. Ignored when ``enzyme_patt`` is ``None``. When ``0``,
        behavior is identical to ``enzyme_patt = None``, and ``enzyme_patt`` is ignored.
        Default: 2

    Returns
    -------
    out : pl.LazyFrame
        The reannotated peptides table

    Raises
    ------
    ValueError
        If neither ``fasta_uri`` nor ``fasta_bytes`` is provided.
    ValueError
        If ``reannotate_decoys == False`` and ``target_column`` is not provided.
    ValueError
        If ``reannotate_decoys == True`` and ``decoy_sequence_column is not None`` but
        either ``target_column`` or ``decoy_accession_prefix`` is not provided.
    """
    if _:
        raise TypeError("Got unexpected positional arguments: %s", _)

    peptides_table = (
        peptides_table
        if isinstance(peptides_table, pl.LazyFrame)
        else peptides_table.lazy()
    )

    if not reannotate_decoys and target_column is None:
        raise ValueError(
            "reannotate_decoys is False, but no target_column provided!"
        )
    if (
        reannotate_decoys
        and decoy_sequence_column is not None
        and target_column is None
    ):
        raise ValueError(
            "decoy_sequence_column was specified, but no target_column provided!"
        )
    if (
        reannotate_decoys
        and decoy_sequence_column is not None
        and decoy_accession_prefix is None
    ):
        raise ValueError(
            "reannotate_decoys is True, but no decoy_accession_prefix provided!"
        )

    n_rows = peptides_table.select(pl.len()).collect().item()
    _logger.info("Will reannotate %d rows", n_rows)

    peptides, sequence_expr = get_sequences(
        peptides_table,
        (
            peptide_column
            if decoy_sequence_column is None
            else pl.when(target_column)
            .then(peptide_column)
            .otherwise(decoy_sequence_column)
        ),
    )

    if fasta_uri is not None:
        if fasta_uri in _FASTA_BYTES_CACHE:
            fasta_bytes = _FASTA_BYTES_CACHE[fasta_uri]
        else:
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
            if len(_FASTA_BYTES_CACHE) >= 2:
                _FASTA_BYTES_CACHE.clear()
            _FASTA_BYTES_CACHE[fasta_uri] = fasta_bytes

    if fasta_bytes is not None:
        annotations = annotate_fasta_bytes(
            peptides,
            fasta_bytes,
            enzyme_patt=enzyme_patt,
            require_termini=require_termini,
        )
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
        reannotate_decoys=reannotate_decoys,
        protein_column=protein_column,
        target_column=target_column,
        decoy_accession_prefix=decoy_accession_prefix,
    )


def get_sequences(
    peptides_table: Union[pl.DataFrame, pl.LazyFrame],
    peptide_column: Union[str, pl.Expr],
) -> Tuple[List[str], pl.Expr]:
    """
    Extract unique peptide sequences from the peptides table.

    Arguments
    ---------
    peptides_table : pl.DataFrame | pl.LazyFrame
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
    peptides = peptides_table
    if isinstance(peptides, pl.DataFrame):
        peptides = peptides.lazy()

    peptide_column = (
        peptide_column
        if isinstance(peptide_column, pl.Expr)
        else pl.col(peptide_column)
    )

    sequence_expr = peptide_column.str.replace_all(
        r"\([^\(\)]*\)|\[[^\[\]]*\]|^.\.|\..$", "", literal=False
    )

    sequences = (
        peptides.select(sequence_expr).unique().collect().to_series().to_list()
    )

    n_seqs = len(sequences)
    n_peps = peptides.select(peptide_column.n_unique()).collect().item()
    _logger.info("Found %d unique sequences from %d peptides", n_seqs, n_peps)

    return sequences, sequence_expr


def _reannotate_with(
    peptides_table: Union[pl.DataFrame, pl.LazyFrame],
    sequence_column: str,
    annotations: Tuple[Iterable[Tuple[str, int]], Iterable],
    target_column: Optional[Union[str, pl.Expr]],
    reannotate_decoys: bool,
    *_,
    protein_column: Optional[Union[str, pl.Expr]] = None,
    decoy_accession_prefix: Optional[str] = None,
) -> pl.LazyFrame:
    """
    Reannotate the peptides table with the provided annotations.

    Arguments
    ---------

    peptides_table : Union[pl.DataFrame, pl.LazyFrame]
        The table containing peptide sequences.
    sequence_column : str
        The column name containing peptide sequences.
    annotations : dict
        The annotations to apply to the peptides table.
    reannotate_decoys : bool
        Whether decoys should be reannotated or not.
    protein_column : Union[str, pl.Expr] (optional)
        Required if ``reannotate_decoys == False``, to determine the original decoy annotations to be preserved.

    Returns
    -------
    out : pl.DataFrame
        The reannotated peptides table.

    Raises
    ------
    ValueError
        If ``reannotate_decoys == False`` and ``target_column`` is not provided.
    """
    if _:
        raise TypeError("Got unexpected positional arguments: %s", _)

    assert (
        reannotate_decoys or protein_column is not None
    ), "protein_column is required if reannotate_decoys is False!"

    assert (
        len(annotations[0]) > 0
    ), "No annotated peptides! Check your dataset!"
    assert len(annotations[1]) > 0, "No annotated proteins! Check your FASTA!"

    peptides = (
        peptides_table.lazy()
        if isinstance(peptides_table, pl.DataFrame)
        else peptides_table
    )

    pep_ids_df = pl.from_records(
        annotations[0],
        orient="row",
        schema=(sequence_column, "__peptide_id"),
    )

    annotations_df = (
        pl.from_records(
            [(p.header, pep) for p in annotations[1] for pep in p.peptides],
            orient="row",
            schema=[
                ("__fasta_protein_id", pl.String),
                ("__peptide_id", pl.Int64),
            ],
        )
        .group_by("__peptide_id")
        .agg("__fasta_protein_id")
    )

    assert (
        len(annotations_df) > 0
    ), "No annotated edges! Did you provide the correct FASTA?"

    target_expr: pl.Expr
    if isinstance(target_column, pl.Expr):
        target_expr = target_column
    elif target_column is None:
        if not reannotate_decoys:
            raise ValueError(
                "reannotate_decoys is False, but no target_column provided!"
            )
        target_expr = pl.lit(True)  # disable decoy handling
    else:
        target_expr = pl.col(target_column)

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
            how="inner",
            validate="m:1",  # join keys should be unique in annotations_df
        )
        .with_columns(
            __protein_id=pl.when(
                ~target_expr,  # peptide is a decoy
            )
            .then(
                protein_column  # original (input) annotation
                if not reannotate_decoys
                else
                # If given, prepend prefix
                (
                    pl.col("__fasta_protein_id").list.eval(
                        # We use replacement with a capture group because lookbehind is not supported by Polars;
                        # if we could use lookaround we could make a zero-width match at the insertion point.
                        pl.element().str.replace(
                            r"^(>?)",
                            "${1}"
                            + decoy_accession_prefix.replace(
                                "$", "$$"
                            ),  # must escape "$"
                            literal=False,
                        )
                    )
                    if decoy_accession_prefix is not None
                    else "__fasta_protein_id"
                )  # we should just use the reannotated IDs
            )
            .otherwise("__fasta_protein_id"),
        )
    )

    n_annot = result.select(pl.len()).collect().item()
    n_unann = peptides.select(pl.len()).collect().item() - n_annot
    _logger.info("Reannotated %d peptides", n_annot)
    if n_unann > 0:
        _logger.warning(
            "Failed to annotate %d peptides! They will be dropped!", n_unann
        )

    return result
