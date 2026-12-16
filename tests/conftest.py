import logging
from pathlib import Path
from random import sample, gauss
from typing import Union

import polars as pl
import pytest

from proffer.graph import edges_to_peptides

logger = logging.getLogger(__name__)


@pytest.fixture(params=["csc", "csr", "coo"])
def sparray_fmt(request):
    return request.param


@pytest.fixture(
    params=[
        "real_precursors_tiny",
        "real_precursors_tiny_eager",
        "real_precursors_small",
        "real_precursors_small_eager",
        "connected_component1",
        "connected_component2",
        "two_components",
        "fully_connected",
    ],
)
def dataset(request) -> Union[pl.DataFrame, pl.LazyFrame]:
    return request.getfixturevalue(request.param)


@pytest.fixture(
    params=[
        "real_precursors_tiny",
        "real_precursors_tiny_eager",
        "real_precursors_small",
        "real_precursors_small_eager",
    ],
)
def real_dataset(request) -> Union[pl.DataFrame, pl.LazyFrame]:
    return request.getfixturevalue(request.param)


@pytest.fixture
def fasta_path(tmp_path) -> Path:
    src = Path("data/proteins.fa")

    dest = tmp_path / src.name

    with open(src, "rb") as f, open(dest, "wb") as t:
        t.write(f.read())  # slurps to memory! OK for test data

    return dest


@pytest.fixture
def fasta_bytes(fasta_path) -> bytes:
    return fasta_path.read_bytes()


@pytest.fixture
def real_precursors() -> pl.LazyFrame:
    return (
        pl.scan_parquet("data/precursors.parquet")
        .with_row_index("_source_row")
        .sort(
            [
                "precursor-qvalue",
                "_source_row",
            ],
            descending=False,
        )
        .select(
            sequence="PeptideStringWithMods",
            proteins="proteins",
            qvalue="precursor-qvalue",
            errprob="precursor-errprob",
        )
    )


@pytest.fixture
def real_precursors_tiny(real_precursors) -> pl.LazyFrame:
    return real_precursors.limit(128)


@pytest.fixture
def real_precursors_tiny_eager(real_precursors_tiny) -> pl.DataFrame:
    return real_precursors_tiny.collect()


@pytest.fixture
def real_precursors_small(real_precursors) -> pl.LazyFrame:
    return real_precursors.limit(1024)


@pytest.fixture
def real_precursors_small_eager(real_precursors_small) -> pl.DataFrame:
    return real_precursors_small.collect()


@pytest.fixture(
    params=[
        "connected_component1",
        "connected_component2",
        "fully_connected",
    ]
)
def connected_component(request):
    """
    A matrix with a single component.
    """
    return request.getfixturevalue(request.param)


@pytest.fixture
def connected_component1() -> pl.DataFrame:
    """
    A simple single-component graph.
    """
    return pl.from_records(
        [
            ("APEPTIDEK", list("AB")),
            ("APEPTLDEK", list("B")),
            ("APEPTIDER", list("A")),
        ],
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def connected_component2() -> pl.DataFrame:
    """
    A simple single-component graph. Guaranteed to share no nodes with `connected_component1`.
    """
    return pl.from_records(
        [
            ("VATVSLPR", list("C")),
            ("VATVSIPR", list("D")),
            ("BARBAK", list("C")),
            ("BARBAR", list("CD")),
        ],
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def fully_connected() -> pl.DataFrame:
    """
    A simple fully-connected graph. Guaranteed to share no nodes with `connected_component1` or `connected_component2`.
    """
    peps = [
        "FIZZBUZZ",
        "FIZZBAZ",
        "BAZFIZZ",
        "BAZFUZZ",
    ]
    prots = list("EFGH")

    return pl.from_records(
        [(pep, prots) for pep in peps],
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def two_components(connected_component1, connected_component2) -> pl.DataFrame:
    """
    A matrix with two components.
    """
    # We can concat because the two components share no nodes
    return pl.concat(
        [
            connected_component1,
            connected_component2,
        ]
    )


@pytest.fixture(
    params=[1000, 2000, 4000, 8000, 16_000, 24_000, 32_000, 48_000, 64_000]
)
def benchmark_real_precursors(request, real_precursors) -> pl.LazyFrame:
    n_precs = request.param

    return real_precursors.limit(n_precs)


@pytest.fixture(params=[100 * int(2**i) for i in range(7)])
def benchmark_mock_edges(request) -> pl.DataFrame:
    n_peps = request.param
    n_prots = int(n_peps / 2)

    # Generate graph
    peps = list(
        map(
            lambda i: chr(ord("A") + i),
            range(n_peps),
        )
    )

    edges = []
    for i in range(n_prots):
        prot = f"prot{i}"
        edges += [
            (pep, prot)
            for pep in sample(
                peps, int(max(1, min(2 ** gauss(4, 1), len(peps))))
            )
        ]

    logger.info(
        "Generated %d mock edges (n_peps=%d, n_prots=%d)}",
        len(edges),
        n_peps,
        n_prots,
    )

    return pl.from_records(
        edges,
        orient="row",
        schema=("sequence", "proteins"),
    )


@pytest.fixture
def benchmark_mock_peptides(benchmark_mock_edges) -> pl.LazyFrame:
    return edges_to_peptides(benchmark_mock_edges)


@pytest.fixture(
    params=[
        # target_column is required
        dict(reannotate_decoys=False),
        # decoy_accession_prefix is required
        dict(
            reannotate_decoys=True,
            target_column="target",
            decoy_sequence_column="sequence",
        ),
        # target_column is required
        dict(
            reannotate_decoys=True,
            decoy_sequence_column="sequence",
            decoy_accession_prefix="DECOY_",
        ),
    ]
)
def invalid_reannotate_kwargs(request):
    """
    Fixture providing multiple invalid sets of reannotate kwargs.
    """
    return request.param


@pytest.fixture
def inference_benchmark(benchmark):
    """Measure process-tree RSS on a separate call after timing."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    import psutil

    parent = psutil.Process()

    def rss_mib():
        total = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        return total / 2**20

    def measure(func, *args, **kwargs):
        benchmark(func, *args, **kwargs)
        # Keep sampling overhead out of pytest-benchmark's timing rounds.
        stop = Event()
        baseline = rss_mib()

        def sample_peak():
            peak = baseline
            while not stop.wait(0.005):
                peak = max(peak, rss_mib())
            return max(peak, rss_mib())

        with ThreadPoolExecutor(max_workers=1) as pool:
            sampler = pool.submit(sample_peak)
            try:
                result = func(*args, **kwargs)
            finally:
                stop.set()
            peak = sampler.result()

        benchmark.extra_info.update(
            baseline_rss_mib=baseline,
            peak_rss_mib=peak,
            rss_growth_mib=peak - baseline,
        )
        return result

    return measure
