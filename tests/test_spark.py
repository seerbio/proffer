"""
Tests for Spark/wheely-mammoth support
"""

import logging

import polars as pl
from pyspark.sql import SparkSession, functions as fns
import pytest

from wheely.mammoth import *

from proffer.spark import *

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
