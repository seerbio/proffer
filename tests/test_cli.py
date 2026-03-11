"""These tests verify that the Proffer CLI works as expected."""

import logging
from pathlib import Path
import shutil
import subprocess

import json
import polars as pl
import pytest

_logger = logging.getLogger(__name__)


def test_cli_help():
    """Test that the basic cli works with the help flag"""
    cmd = ["proffer", "--help"]
    subprocess.run(cmd, check=True)


@pytest.fixture(scope="module")
def percolator_output_file():
    return Path("data") / "percolator.txt"


@pytest.fixture(scope="module")
def input_file(tmpdir_factory, percolator_output_file):
    return shutil.copy(percolator_output_file, tmpdir_factory.mktemp("input"))


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--no-reannotate"],
        *[
            ["--heuristic", heur]
            for heur in ["len", "nsp", "errprob", "qvalue"]
        ],
        *[
            ["--weight-column", "q-value", f"--use-{app}-weight"]
            for app in ["sum", "max"]
        ],
    ],
)
@pytest.mark.parametrize("verbosity", ["qqq", "qq", "q", "v", "vv"])
def test_cli(input_file, args, verbosity):
    cmd = [
        "proffer",
        str(input_file),
        "--format",
        "tsv",
        "--qvalue-threshold",
        "0.01",
        "--qvalue-column",
        "q-value",
        "--errprob-column",
        "posterior_error_prob",
        *args,
        f"-{verbosity}",
    ]

    result = subprocess.run(
        cmd,
        check=True,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    )

    # Throws if output is invalid
    res_dicts = json.loads(result.stdout)
    for d in res_dicts:
        assert "peptide" in d
        assert "protein_group" in d
        assert "proteotypic" in d


def test_cli_output(input_file, tmp_path):
    """
    Test writing output to a file
    """
    output = tmp_path / "output.parquet"
    cmd = [
        "proffer",
        str(input_file),
        "--format",
        "tsv",
        "--qvalue-threshold",
        "0.01",
        "--qvalue-column",
        "q-value",
        "--output",
        str(output),
    ]

    subprocess.run(
        cmd,
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
    )

    res_tbl = pl.scan_parquet(output)

    assert dict(res_tbl.collect_schema()) == {
        "peptide": pl.String,
        "protein_group": pl.List(pl.String),
        "proteotypic": pl.Boolean,
    }


@pytest.mark.parametrize(
    "reannotate_flags",
    [
        [],
        ["--reannotate-decoys"],
        ["--no-reannoate-decoys", "--target-column", "target"],
        # will use default prefix
        [
            "--reannotate-decoys",
            "--target-column",
            "target",
            "--decoy-sequence-column",
            "peptide",
        ],
        [
            "--reannotate-decoys",
            "--target-column",
            "target",
            "--decoy-sequence-column",
            "peptide",
            "--decoy-accession-prefix",
            "XXX_",
        ],
        [
            "--reannotate-enzyme-pattern",
            r"(?<=[KR])(?!P)",
        ],
        [
            "--reannotate-require-termini",
            "1",
        ],
    ],
)
def test_cli_reannotate(input_file, fasta_path, reannotate_flags):
    cmd = [
        "proffer",
        str(input_file),
        "--format",
        "tsv",
        "--qvalue-threshold",
        "0.01",
        "--qvalue-column",
        "q-value",
        "--errprob-column",
        "posterior_error_prob",
        "--reannotate",
        "--fasta",
        str(fasta_path),
        *reannotate_flags,
    ]

    # TODO! Test data is incomplete!
    if "--target-column" in cmd:
        pytest.skip("Test data lacks target/decoy flags!")

    result = subprocess.run(
        cmd,
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    )

    _logger.warning("%s", result.stderr.decode())

    result.check_returncode()

    # Throws if output is invalid
    res_dicts = json.loads(result.stdout)
    for d in res_dicts:
        assert "peptide" in d
        assert "protein_group" in d
        assert "proteotypic" in d
        assert "all_proteins" in d


@pytest.mark.parametrize(
    "reannotate_flags",
    [
        # invalid w/o target col!
        ["--no-reannotate-decoys"],
        # invalid w/o target col!
        [
            "--reannotate-decoys",
            "--decoy-sequence-column",
            "peptide",
            "--decoy-accession-prefix",
            "DECOY_",
        ],
        # invalid regex!
        [
            "--reannotate-enzyme-pattern",
            "(?<invalid)",
        ],
        # invalid number of termini!
        [
            "--reannotate-require-termini",
            "3",
        ],
    ],
)
def test_cli_reannotate_invalid(input_file, fasta_path, reannotate_flags):
    cmd = [
        "proffer",
        str(input_file),
        "--format",
        "tsv",
        "--qvalue-threshold",
        "0.01",
        "--qvalue-column",
        "q-value",
        "--errprob-column",
        "posterior_error_prob",
        "--reannotate",
        "--fasta",
        str(fasta_path),
        *reannotate_flags,
    ]

    result = subprocess.run(
        cmd,
        check=False,
        stdin=subprocess.DEVNULL,
        capture_output=True,
    )

    _logger.warning("%s", result.stderr.decode())

    with pytest.raises(subprocess.CalledProcessError):
        result.check_returncode()
