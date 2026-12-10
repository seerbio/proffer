"""
`proffer.io` -- input/output functionality
"""

import logging as _logging
from os import PathLike as _PathLike
from sys import stdout as _stdout
from urllib.parse import urlparse as _urlparse

import fsspec as _fsspec
from fsspec.implementations.local import LocalFileSystem as _LocalFileSystem
import polars as _pl

_logger = _logging.getLogger(__name__)


def read_dataset(
    location: _PathLike,
    format: str,
    peptide_column: str,
    protein_column: str,
    protein_delim: str,
    qvalue_threshold: float,
    qvalue_column: str,
    **kwargs,
):
    """
    Read a dataset using Polars

    Handles reading the file and parsing string-valued protein ID column (if necessary).
    """
    fs = get_filesystem(str(location))

    if format == "tsv":
        format = "csv"
        kwargs = dict(
            kwargs,
            separator="\t",
        )

    reader = getattr(_pl, f"scan_{format}")

    df: _pl.LazyFrame
    with fs.open(location, "rb") as f:
        df = reader(f, **kwargs)

    schema = df.collect_schema()

    assert (
        peptide_column in schema
    ), f"Did not find peptide_column ({peptide_column}) in ({list(schema.keys())})"
    assert (
        protein_column in schema
    ), f"Did not find protein_column ({protein_column}) in ({list(schema.keys())})"

    if qvalue_threshold:
        assert qvalue_column, f"qvalue_column not specified!"
        assert (
            qvalue_column in schema
        ), f"Did not find qvalue_column ({qvalue_column}) in ({list(schema.keys())})"

        df = df.filter(
            _pl.col(qvalue_column) <= qvalue_threshold,
        )

    if schema[protein_column] == _pl.List:
        # OK
        return df

    assert (
        protein_delim
    ), "You must specify the protein_delim used to separate protein IDs!"

    return df.with_columns(
        **{
            protein_column: _pl.col(protein_column).str.split(protein_delim),
        }
    )


def write_result(result, location=None):
    """
    Write the results of inference to the given location, or stdout.

    Parameters
    ----------
    result : polars.DataFrame
        The results of inference
    location : PathLike
        The location to write the results to. If unspecified or ``None``, write to stdout.
    """
    if location is None:
        result.write_json(_stdout.buffer)
        return

    with get_filesystem(location).open(location, "w") as f:
        # TODO: allow picking a format
        result.write_parquet(location)


def get_filesystem(uri: str, **kwargs) -> _fsspec.AbstractFileSystem:
    """
    Parse the provided URI's scheme part and provide an appropriate file system
    implementation for interacting with such files.

    **Note:** this method will assume that inputs without a URI scheme refer
    to a local file.

    kwargs will be passed to :py:func:`fsspec.filesystem()`
    """
    try:
        # Try to parse the URI, assuming `file` scheme if none is specified
        scheme = get_uri_scheme(uri)
    except ValueError as ex:
        raise ValueError(
            f"Unable to determine file system for URI {uri}"
        ) from ex

    try:
        return _fsspec.filesystem(scheme, **kwargs)
    except ValueError as ex:
        _logger.warning(
            "Unable to get filesystem, treating as local path", exc_info=True
        )
        return _LocalFileSystem()


def get_uri_scheme(uri):
    """
    Parse the provided URI's scheme part and return it.

    IMPORTANT: this method assumes that inputs without a URI scheme refer
    to a local file and will return ``"file"``.
    """
    return _urlparse(uri, scheme="file", allow_fragments=False).scheme
