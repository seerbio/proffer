"""
`proffer.py`: CLI for Proffer
"""

import logging
from time import time as _time

import click
import polars as _pl

from . import infer
from .io import read_dataset, write_result

_logger = logging.getLogger(__name__)

__all__ = ["main"]


@click.command(
    help="""
    Perform protein inference on peptide identification results
    """
)
@click.argument(
    "location",
)
@click.option(
    "-f",
    "--format",
    required=False,
    default="csv",
    help='The format of the file, e.g. "csv", "parquet", etc.',
)
@click.option(
    "--peptide-column",
    required=False,
    default="peptide",
    help="The name of the column giving peptide identifiers",
)
@click.option(
    "--proteins-column",
    required=False,
    default="proteinIds",
    help="The name of the column giving proteins identifiers",
)
@click.option(
    "--protein-delim",
    required=False,
    default=";",
    help="The delimiter between protein identifiers, if using a string-valued column",
)
@click.option(
    "--qvalue-threshold",
    required=False,
    help="If specified, use only peptides with q-value less than the given threshold",
)
@click.option(
    "--heuristic",
    required=False,
    default="len",
    help='The built-in heuristic used to compute peptide/protein weights. One of "len", "nsp", "errprob", "qvalue".',
)
@click.option(
    "--errprob-column",
    required=False,
    default="posterior_error_prob",
    help='The name of the column giving peptide posterior error probabilities (required if heuristic is "nsp" or "errprob")',
)
@click.option(
    "--qvalue-column",
    required=False,
    default="q-value",
    help='The name of the column giving peptide q-values (required if heuristic is "qvalue", or if a qvalue-threshold is used)',
)
@click.option(
    "--weight-column",
    required=False,
    help="The name of a column giving peptide weights. If specified, heuristic is ignored.",
)
@click.option(
    "--use-max-weight/--use-sum-weight",
    required=False,
    default=True,
    help="If peptide weights should be combined by max or sum to determine protein weights. Ignored unless weight-column is specified.",
)
@click.option(
    "--reannotate/--no-reannotate",
    is_flag=True,
    required=False,
    default=True,
    help="Enable reannotation of peptides using the specified FASTA. Has no effect if --fasta is not specified.",
)
@click.option(
    "--fasta",
    required=False,
    default=None,
    help="The path or URI to a FASTA file to use for reannotation. If unspecified, reannotation is disabled.",
)
@click.option(
    "--reannotate-decoys/--no-reannotate-decoys",
    is_flag=True,
    required=False,
    default=True,
    help="If decoys should be reannotated. Ignored if --no-reannotate is specified. Reannotation behavior can be controlled with the --decoy-sequence-column and --decoy-accession-prefix options.",
)
@click.option(
    "--target-column",
    required=False,
    default=None,
    help="The name of a column giving target/decoy status. You must specify --target-column or --decoy-column when --no-reannotate-decoys or --decoy-sequence-column is specified.",
)
@click.option(
    "--decoy-column",
    required=False,
    default=None,
    help="The name of a column giving target/decoy status. You must specify --target-column or --decoy-column when --no-reannotate-decoys or --decoy-sequence-column is specified.",
)
@click.option(
    "--decoy-sequence-column",
    required=False,
    default=None,
    help="The name of a column which will be used as the sequence for reannotating decoy peptides.",
)
@click.option(
    "--decoy-accession-prefix",
    required=False,
    default="DECOY_",
    help="A prefix that will be prepended to protein identifiers for decoy peptides. (Default: DECOY_)",
)
@click.option(
    "--reannotate-enzyme-pattern",
    required=False,
    default=None,
    help="A regular expression pattern that will give a zero-width match at enzymatic cleavage sites.",
)
@click.option(
    "--reannotate-require-termini",
    type=click.IntRange(0, 2),
    required=False,
    default=None,
    help="The number of required enzymatic termini for peptide-protein connections when reannotating. Ignored unless --reannotate-enzyme-pattern is specified. (Default: 2)",
)
@click.option(
    "-o",
    "--output",
    required=False,
    help="File path or URI where results should be written",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase the level of verbosity. May be specified multiple times.",
)
@click.option(
    "-q",
    "--quiet",
    count=True,
    help="Decrease the level of verbosity. May be specified multiple times.",
)
def main(
    location,
    format,
    peptide_column,
    proteins_column,
    protein_delim,
    qvalue_threshold,
    heuristic,
    errprob_column,
    qvalue_column,
    weight_column,
    use_max_weight,
    reannotate,
    fasta,
    reannotate_decoys,
    target_column,
    decoy_column,
    decoy_sequence_column,
    decoy_accession_prefix,
    reannotate_enzyme_pattern,
    reannotate_require_termini,
    output,
    verbose,
    quiet,
):
    """
    Perform protein inference on peptide identification results

    For details on available options, run:

    .. code :: shell

        proffer --help
    """

    set_log_level(verbose, quiet)

    start = _time()

    reannotate = bool(reannotate) and (fasta is not None)
    if not reannotate:
        reannotate_kwargs = None
    else:
        reannotate_kwargs = dict(
            reannotate_decoys=reannotate_decoys,
            decoy_sequence_column=decoy_sequence_column,
            decoy_accession_prefix=decoy_accession_prefix,
            enzyme_patt=reannotate_enzyme_pattern,
            require_termini=reannotate_require_termini,
        )

        if target_column is not None and decoy_column is not None:
            raise ValueError(
                "Cannot specify both target_column and decoy_column!"
            )
        elif target_column is not None:
            reannotate_kwargs["target_column"] = _pl.col(target_column).cast(
                _pl.Boolean
            )
        elif decoy_column is not None:
            reannotate_kwargs["target_column"] = ~_pl.col(decoy_column).cast(
                _pl.Boolean
            )

    result = infer(
        read_dataset(
            location,
            format,
            peptide_column,
            proteins_column,
            protein_delim,
            float(qvalue_threshold) if qvalue_threshold is not None else None,
            qvalue_column,
        ),
        peptide_column=peptide_column,
        protein_column=proteins_column,
        heuristic=heuristic,
        errprob_column=errprob_column,
        qvalue_column=qvalue_column,
        weight_column=weight_column,
        use_max_weight=use_max_weight,
        reannotate=reannotate,
        fasta_uri=fasta,
        reannotate_kwargs=reannotate_kwargs,
    )

    stop = _time()

    _logger.info(
        "Finished inference for %d peptides in %.02f sec",
        len(result),
        stop - start,
    )
    _logger.info(
        "Found %d protein groups",
        result.lazy()
        .select(
            _pl.col("protein_group").list.sort().list.join(";").n_unique(),
        )
        .collect()
        .item(),
    )

    write_result(result, location=output)


def set_log_level(verbose: int, quiet: int):
    """
    Set up the logger based on the specified flags.
    """

    if verbose and quiet:
        raise ValueError(
            "The --verbose and --quiet flags are mutually exclusive!"
        )

    _def = 2  # WARNING
    _lvls = [
        logging.CRITICAL,
        logging.ERROR,
        logging.WARNING,
        logging.INFO,
        logging.DEBUG,
    ]

    logging.basicConfig(
        level=_lvls[max(0, min(len(_lvls) - 1, _def - quiet + verbose))]
    )
