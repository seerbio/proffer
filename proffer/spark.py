"""
Utilities for using Proffer with Spark-based (e.g. ``wheely-mammoth``/Scry) datasets.
"""

import logging

import polars as _pl
from pyspark.sql import DataFrame as _SparkFrame
from pyspark.sql import functions as _fns
from pyspark.sql import types as _spark_types

from wheely.mammoth import (
    PsmDataset,
    ConfidenceDataset,
)

from . import infer as _infer

_logger = logging.getLogger(__name__)

__all__ = ["infer_spark"]


def infer_spark(
    dataset: PsmDataset, qvalue_threshold=None, **kwargs
) -> _pl.DataFrame:
    """
    Perform protein inference on a ``wheely-mammoth`` dataset

    Parameters
    ----------
    dataset : PsmDataset
        A `wheely-mammoth` dataset.
    qvalue_threshold : float, optional
        Threshold that will be applied to peptides prior to inference.
        If unspecified or ``None``, all peptides are included.
    kwargs :
        Keyword arguments are passed to :py:func:`~proffer.infer.infer`.

    Returns
    -------
    out : polars.DataFrame
        For more information, see :py:func:`~proffer.infer.infer`.
    """
    reannotate_kwargs = kwargs.pop("reannotate_kwargs", dict())

    tbl = wheely_to_peptides(
        dataset,
        qvalue_threshold=qvalue_threshold,
        weight_column=kwargs.get("weight_column", None),
        heuristic=kwargs.get("heuristic", None),
        decoy_sequence_column=reannotate_kwargs.get(
            "decoy_sequence_column", None
        ),
    )

    if kwargs.get("reannotate", False):
        if (
            not reannotate_kwargs.get("reannotate_decoys", False)
            or reannotate_kwargs.get("decoy_sequence_column", None) is not None
        ):
            assert (
                dataset.target_column in tbl.columns
            ), "Did not find target column in reduced dataset!"
            reannotate_kwargs["target_column"] = dataset.target_column

    try:
        pldf = _pl.from_arrow(tbl._collect_as_arrow())
    except Exception:
        pldf = _pl.from_pandas(tbl.toPandas())

    res = _infer(
        pldf,
        **dict(
            dict(
                peptide_column=dataset.peptide_column,
                protein_column=dataset.protein_column,
                **{
                    a: c
                    for a in ["qvalue_column", "errprob_column"]
                    if (c := getattr(dataset, a, None)) is not None
                },
            ),
            reannotate_kwargs=reannotate_kwargs,
            **kwargs,
        ),
    )

    return res


def wheely_to_peptides(
    ds: PsmDataset,
    *_,
    qvalue_threshold=None,
    weight_column=None,
    heuristic=None,
    decoy_sequence_column=None,
) -> _SparkFrame:
    """
    Reduce a ``wheely-mammoth`` dataset into a table of peptide and proteins

    **In most cases, this method should not be called directly!**
    Instead, most users should call :py:func:`infer_spark`, which allows passing
    appropriate kwargs to :py:func:`~proffer.infer.infer`.
    """
    if qvalue_threshold is not None:
        qval_col = getattr(ds, "qvalue_column", None)
        assert (
            qval_col is not None
        ), "Can't filter by q-value: dataset has no qvalue_column"

        _data = ds.data.filter(_fns.col(qval_col) <= qvalue_threshold)
    else:
        _data = ds.data

    protein_data_type = ds.data.schema[ds.protein_column].dataType
    split_after_agg = False
    if protein_data_type == _spark_types.StringType():
        assert (
            ds.protein_delim is not None
        ), "Dataset has no protein_delim, but protein ID column is string-valued!"
        split_after_agg = True
    else:
        assert protein_data_type == _spark_types.ArrayType(
            _spark_types.StringType(), False
        ), "Dataset does not have list-valued protein ID column!"

    if weight_column is not None:
        score_col, score_agg = weight_column, _fns.max
    elif heuristic == "qvalue":
        score_col, score_agg = getattr(ds, "qvalue_column", None), _fns.min
    elif heuristic in ("errprob", "nsp"):
        score_col, score_agg = getattr(ds, "errprob_column", None), _fns.min
    else:
        score_col, score_agg = None, None

    score_cols = [score_col] if score_col is not None else []

    if decoy_sequence_column == ds.peptide_column:
        _logger.debug(
            "Ignoring decoy_sequence_column; it is the same as the dataset's peptide_column! (%s)",
            ds.peptide_column,
        )
        decoy_sequence_column = None

    _data = _data.select(
        ds.peptides,
        ds.proteins,
        *score_cols,
        ds.targets,
        *(
            c
            for c in [
                decoy_sequence_column,
            ]
            if c is not None
        ),
    )
    if split_after_agg:
        _data = _data.filter(
            ds.proteins.isNotNull() & (_fns.length(ds.proteins) > 0)
        )
    else:
        _data = _data.filter(
            ds.proteins.isNotNull() & (_fns.size(ds.proteins) > 0)
        )

    all_cols = [
        ds.peptide_column,
        ds.protein_column,
        *score_cols,
        ds.target_column,
        *(c for c in [decoy_sequence_column] if c is not None),
    ]

    assert len(all_cols) == len(
        set(all_cols)
    ), f"Duplicate columns in aggregated peptides table: {all_cols}"

    agg_df = _data.groupBy(
        ds.peptides,
    ).agg(
        # These are invariant within a peptide group.
        _fns.first(ds.protein_column).alias(ds.protein_column),
        *(score_agg(score_col).alias(score_col) for score_col in score_cols),
        _fns.first(ds.targets).alias(ds.target_column),
        *(
            _fns.first(c).alias(decoy_sequence_column)
            for c in [decoy_sequence_column]
            if c is not None
        ),
    )
    if split_after_agg:
        agg_df = agg_df.withColumn(
            ds.protein_column, _fns.split(ds.protein_column, ds.protein_delim)
        ).filter(_fns.size(ds.proteins) > 0)

    return agg_df
