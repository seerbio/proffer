"""
Tests for Spark/wheely-mammoth support
"""

import logging

import polars as pl
from pyspark.sql import SparkSession, functions as fns
import pytest

from wheely.mammoth import *

from proffer.spark import *
from proffer.spark import wheely_to_peptides

from .test_infer import assert_valid_grouping_table

logger = logging.getLogger(__name__)


def quiet_py4j():
    """Suppress spark logging for the test context."""
    logger = logging.getLogger("py4j")
    logger.setLevel(logging.WARN)


@pytest.fixture(scope="session")
def spark_session(request):
    """Fixture for creating a spark context."""

    spark = (
        SparkSession.builder.master("local[2]")
        # .config('spark.jars.packages', 'com.databricks:spark-avro_2.11:3.0.1')
        .appName("pytest-pyspark-local-testing")
        # .enableHiveSupport()
        .getOrCreate()
    )
    request.addfinalizer(lambda: spark.stop())

    quiet_py4j()
    return spark


@pytest.fixture(params=[True, False])
def spark_dataset(request, spark_session, real_dataset):
    dataset = real_dataset

    if isinstance(dataset, pl.LazyFrame):
        pytest.skip("Skipping lazy test dataset")

    df = spark_session.createDataFrame(
        dataset.with_columns(
            proteins=pl.col("proteins").list.join(";"),
        ).to_pandas(use_pyarrow_extension_array=True)
    )

    if any(c in dataset.columns for c in ["qvalue", "errprob"]):
        result = ConfidenceDataset(
            df.withColumns(
                {
                    "target": fns.lit(True),
                }
            ),
            target_column="target",
            spectrum_columns=[],
            score_columns=[],
            peptide_column="sequence",
            protein_column="proteins",
            protein_delim=";",
            **{
                p: c
                for p, c in dict(
                    qvalue_column="qvalue",
                    errprob_column="errprob",
                ).items()
                if c in dataset.columns
            },
        )
    else:
        result = PsmDataset(
            df.withColumns(
                {
                    "target": fns.lit(True),
                }
            ),
            target_column="target",
            spectrum_columns=[],
            score_columns=[],
            peptide_column="sequence",
            protein_column="proteins",
            protein_delim=";",
        )

    if request.param:
        return result.with_data(
            result.data.withColumn(
                result.protein_column,
                fns.split(result.proteins, result.protein_delim),
            ),
            protein_delim=None,
        )
    else:
        return result


@pytest.mark.parametrize("heuristic", ["len", "nsp", "errprob", "qvalue"])
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(qvalue_threshold=0.01),
        dict(reannotate=True),
        dict(reannotate=True, reannotate_kwargs=dict(reannotate_decoys=False)),
        dict(
            reannotate=True,
            reannotate_kwargs=dict(
                reannotate_decoys=True,
                decoy_sequence_column="sequence",
                decoy_accession_prefix="DECOY_",
            ),
        ),
    ],
)
def test_infer_spark(spark_dataset, heuristic, fasta_bytes, kwargs):
    if (getattr(spark_dataset, "errprob_column", None) is None) and (
        heuristic in {"nsp", "errprob"}
    ):
        pytest.skip(f"Can't apply heuristic {heuristic} on this dataset")

    if getattr(spark_dataset, "qvalue_column", None) is None:
        if heuristic in {"qvalue"}:
            pytest.skip(f"Can't apply heuristic {heuristic} on this dataset")

        if "qvalue_threshold" in kwargs:
            pytest.skip("Can't test thresholding on this dataset")

    if kwargs.get("reannotate", False):
        kwargs["fasta_bytes"] = fasta_bytes

    result = infer_spark(spark_dataset, heuristic=heuristic, **kwargs)

    assert_valid_grouping_table(result)


def test_wheely_to_peptides_reduces_scores(spark_session, real_precursors):
    peptide = (
        real_precursors.group_by("sequence")
        .len()
        .filter(pl.col("len") > 1)
        .sort("sequence")
        .select("sequence")
        .collect()
        .item(0, 0)
    )
    peptide_data = (
        real_precursors.filter(pl.col("sequence") == peptide).collect().head(2)
    )
    # Make the heuristic optima disagree: qvalue-first selection keeps the
    # first row, although the second row has the better error probability.
    peptide_data = peptide_data.with_columns(
        pl.Series("qvalue", [0.01, 0.02]),
        pl.Series("errprob", [0.1, 0.01]),
    )
    pandas_df = peptide_data.with_columns(
        proteins=pl.col("proteins").list.join(";")
    ).to_pandas(use_pyarrow_extension_array=True)
    spark_df = (
        spark_session.createDataFrame(pandas_df)
        .withColumn("target", fns.lit(True))
        .withColumn("custom_weight", -fns.col("errprob"))
    )
    dataset = ConfidenceDataset(
        spark_df,
        target_column="target",
        spectrum_columns=[],
        score_columns=[],
        peptide_column="sequence",
        protein_column="proteins",
        protein_delim=";",
        qvalue_column="qvalue",
        errprob_column="errprob",
    )

    for heuristic, score_column, aggregation in [
        ("qvalue", "qvalue", "min"),
        ("errprob", "errprob", "min"),
        ("nsp", "errprob", "min"),
        # A distinct explicit weight overrides the heuristic and uses max.
        ("len", "custom_weight", "max"),
    ]:
        # Put the non-selected value first so replacing min/max with first() fails.
        order = (
            fns.col(score_column).desc()
            if aggregation == "min"
            else fns.col(score_column).asc()
        )
        data = (
            dataset.data.filter(fns.col(dataset.peptide_column) == peptide)
            .coalesce(1)
            .sortWithinPartitions(order)
        )
        reduced = wheely_to_peptides(
            dataset.with_data(data),
            heuristic=heuristic,
            weight_column=score_column if aggregation == "max" else None,
        )
        actual = (
            reduced.filter(fns.col(dataset.peptide_column) == peptide)
            .select(score_column)
            .first()[0]
        )
        aggregate = fns.min if aggregation == "min" else fns.max
        expected = data.agg(aggregate(score_column)).first()[0]

        assert actual == expected, (heuristic, score_column, aggregation)


def test_infer_spark_reannotate(spark_dataset, fasta_bytes):
    result = infer_spark(
        spark_dataset, reannotate=True, fasta_bytes=fasta_bytes
    )

    assert_valid_grouping_table(result)


def test_infer_spark_invalid_reannotate_kwargs(
    spark_dataset, fasta_bytes, invalid_reannotate_kwargs
):
    if "target_column" not in invalid_reannotate_kwargs and (
        not invalid_reannotate_kwargs["reannotate_decoys"]
        or "decoy_sequence_column" in invalid_reannotate_kwargs
    ):
        pytest.skip("infer_spark provides target column")

    with pytest.raises(ValueError):
        infer_spark(
            spark_dataset,
            reannotate=True,
            fasta_bytes=fasta_bytes,
            reannotate_kwargs=invalid_reannotate_kwargs,
        )
