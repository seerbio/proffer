from itertools import chain
import logging

import polars as pl
import pytest
from scipy.sparse import block_diag, csr_array

from proffer.graph import edges_to_peptides, build_sparse_graph, to_canonical
from proffer.infer import *
from proffer.infer import _solve_all_components_csr

logger = logging.getLogger(__name__)


def assert_valid_grouping(result, *_, n_peps=None, peptides=None):
    """
    Asserts that `result` is a valid grouping.
    """
    assert all(list(ps) for ps, _ in result), "Some protein sets are empty!"
    assert all(list(ps) for _, ps in result), "Some peptide sets are empty!"

    # Check for shared peptides/proteins
    edges = pl.from_records(
        [
            (pep, prot, i)
            for i, (prots, peps) in enumerate(result)
            for pep in peps
            for prot in prots
        ],
        orient="row",
        schema=("peptide", "protein", "group"),
    )

    # Check for shared peptides
    shared_peps = (
        edges.group_by("peptide")
        .agg(
            num=pl.col("group").n_unique(),
            proteins="protein",
        )
        .filter(pl.col("num") > 1)
    )
    assert len(shared_peps) == 0, "Some peptides were shared! " + str(
        shared_peps
    )

    # Check for shared proteins
    shared_prots = (
        edges.group_by("protein")
        .agg(
            num=pl.col("group").n_unique(),
            peptides="peptide",
        )
        .filter(pl.col("num") > 1)
    )
    assert len(shared_prots) == 0, "Some proteins were shared! " + str(
        shared_prots
    )

    if peptides is not None:
        assert set(chain(*(ps for _, ps in result))) == set(
            peptides
        ), "Wrong set of peptides after inference!"
    elif n_peps is not None:
        assert set(chain(*(ps for _, ps in result))) == set(
            range(n_peps)
        ), "Wrong set of peptides after inference!"
    else:
        logger.warning(
            "Peptide set was not specified; skipping assertion! This will be a failure in the future!"
        )


def assert_valid_grouping_table(result, peptides=None):
    assert isinstance(result, pl.DataFrame)

    result = result.drop("all_proteins", strict=False)

    assert dict(result.schema) == dict(
        peptide=pl.String,
        protein_group=pl.List(pl.String),
        proteotypic=pl.Boolean,
    )

    pairs = (
        result.group_by("protein_group")
        .agg(
            pl.col("peptide").unique(),
        )
        .rows()
    )
    pairs = [(set(ks), set(vs)) for ks, vs in pairs]

    assert_valid_grouping(pairs, peptides=peptides)


@pytest.fixture(params=["numba", "legacy"])
def component_parallel_kwargs(request):
    """Only None selects the compiled solver. An empty dict uses Joblib defaults."""
    return None if request.param == "numba" else {}


@pytest.fixture(params=["csc", "csr", None])
def infer_form(request):
    return request.param


def infer_sparse_graph_numba(mat, weights=None, use_max_weight=False):
    """Give the CSR solver one block containing the entire graph."""
    mat = to_canonical(mat, "csr")
    rows, cols = mat.shape
    n, ps, proteins, qs, peptides, ptyp = _solve_all_components_csr(
        1,
        np.arange(rows, dtype=np.int64),
        np.array([0, rows], dtype=np.int64),
        np.arange(cols, dtype=np.int64),
        np.array([0, cols], dtype=np.int64),
        mat.indptr.astype(np.int64, copy=False),
        mat.indices.astype(np.int64, copy=False),
        np.ones(rows) if weights is None else np.asarray(weights, dtype=float),
        use_max_weight,
    )
    groups = [
        (proteins[ps[i] : ps[i + 1]], peptides[qs[i] : qs[i + 1]])
        for i in range(n)
    ]
    return groups, ptyp


def infer_sparse_conncomp_numba(mat, *args, **kwargs):
    return infer_sparse_conncomp(mat, *args, **kwargs)


@pytest.fixture(
    params=[
        infer_sparse_graph,
        infer_sparse_conncomp,
        infer_sparse_graph_numba,
        infer_sparse_conncomp_numba,
    ]
)
def inference_method(request, infer_form):
    solver = request.param
    if solver in (infer_sparse_graph_numba, infer_sparse_conncomp_numba):
        if infer_form != "csr":
            pytest.skip("Numba always uses CSR")
        return solver

    def method(mat, *args, **kwargs):
        if mat.format == "coo" and infer_form is None:
            pytest.skip("Direct and legacy inference require indexable arrays")
        if solver is infer_sparse_conncomp:
            if mat.format == "coo":
                mat = to_canonical(mat, infer_form)
            return infer_sparse_conncomp(
                mat, *args, infer_form=infer_form, parallel_kwargs={}, **kwargs
            )
        if infer_form is not None:
            mat = to_canonical(mat, infer_form)
        return infer_sparse_graph(mat, *args, **kwargs)

    return method


def normalized_groups(groups):
    """Ignore ordering but retain every protein and peptide assignment."""
    return sorted((sorted(ps), sorted(qs)) for ps, qs in groups)


def test_infer_sparse_graph(inference_method, dataset):
    """
    Test that inference performs as expected on a variety of datasets
    """
    mat, *_ = build_sparse_graph(dataset)

    grps, proteotypic = inference_method(mat)

    assert_valid_grouping(grps, n_peps=mat.shape[0])


def test_inference_ignores_explicit_zero(inference_method):
    """A stored zero must not connect two independent peptide-protein pairs."""
    mat = csr_array(([1, 0, 1], [0, 1, 1], [0, 2, 3]), shape=(2, 2))
    assert mat.has_canonical_format
    assert mat.nnz == 3

    groups, proteotypic = inference_method(mat)

    assert normalized_groups(groups) == [([0], [0]), ([1], [1])]
    np.testing.assert_array_equal(proteotypic, [True, True])


def test_infer_sparse_graph_single_component(
    inference_method, connected_component
):
    """
    Test inference on a single component
    """
    mat, peps, prots = build_sparse_graph(connected_component)

    grps, proteotypic = inference_method(mat)

    assert_valid_grouping(grps, n_peps=len(peps))


def test_infer_sparse_graph_fully_connected(inference_method, fully_connected):
    """
    Test inference on a single fully-connected component returns a single group with all peptides/proteins.
    """
    mat, peps, prots = build_sparse_graph(fully_connected)

    grps, proteotypic = inference_method(mat)

    assert (
        len(grps) == 1
    ), "Got multiple groups from a single fully-connected component!"

    (grp,) = grps

    np.testing.assert_array_equal(grp[1], list(range(mat.shape[1])))
    np.testing.assert_array_equal(grp[0], list(range(mat.shape[1])))

    assert_valid_grouping(grps, n_peps=len(peps))


@pytest.mark.parametrize("union_form", ["csc", "csr"])
def test_infer_sparse_graph_union_of_components_gives_union_of_groups(
    inference_method, connected_component1, connected_component2, union_form
):
    """
    Test that separate inference on components matches the result of combined inference.
    """
    mats = list(
        map(
            lambda ds: build_sparse_graph(ds)[0],
            [connected_component1, connected_component2],
        )
    )
    expected = []
    flags = []
    row_offset = col_offset = 0
    for mat in mats:
        groups, ptyp = inference_method(mat)
        expected.extend(
            (prots + col_offset, peps + row_offset) for prots, peps in groups
        )
        flags.append(ptyp)
        # Discarded proteins still occupy columns in the block diagonal.
        row_offset += mat.shape[0]
        col_offset += mat.shape[1]

    diag = to_canonical(block_diag(mats), union_form)
    groups, ptyp = inference_method(diag)
    assert normalized_groups(groups) == normalized_groups(expected)
    np.testing.assert_array_equal(ptyp, np.concatenate(flags))


def test_inference_subsumes_samesets(inference_method):
    """
    When proteins share the same set of peptides they should be grouped.
    """
    mat, peps, prots = build_sparse_graph(
        pl.from_records(
            list(
                {
                    "APEPTIDEK": list("AB"),
                    "BPEPTIDEK": list("AB"),
                }.items()
            ),
            orient="row",
            schema={
                "sequence": pl.String,
                "proteins": pl.List(pl.String),
            },
        )
    )

    res, _ = inference_method(mat)

    logger.info("Got result: %s", res)

    assert 1 == len(res), "Wrong number of groups!"
    assert "B" in {prots[j] for j in res[0][0]}, "Protein B was not subsumed"

    assert_valid_grouping(res)


def test_subsume_logic(inference_method):
    """
    Test a real-world case in which it's possible for subsuming logic to incorrect
    place a protein in multiple groups. Note that this case requires that ties be
    handled in a specific way to show the problematic behavior.
    """
    # We must force the _order_ of proteins to ensure we test the tie resolution we want
    prots = ["O95433-2", "O95433"]

    peps = ["VFTTQELVQAFTHAPATLEADR", "GIPAPEEER", "TLFLAVQVQNEEGK"]
    mat = csr_array(
        np.array(
            [
                [1, 1],  # VFTTQELVQAFTHAPATLEADR
                [1, 1],  # GIPAPEEER
                [0, 1],  # TLFLAVQVQNEEGK
            ]
        )
    )

    # With default weights and use_max_weight, all proteins will tie, so first will be taken
    res, ptyp = inference_method(mat, use_max_weight=True)

    logger.info("Got result: %s", res)
    logger.info("Got proteotypicity: %s", ptyp)

    assert len(res) == 2, "Wrong number of groups"

    exp = [{"O95433"}, {"O95433-2"}]
    actual = sorted(
        list({prots[k] for k in ks} for ks, _ in res), key=lambda ps: min(ps)
    )
    assert actual == exp, f"Got unexpected groups: {actual}\nExpected: {exp}"

    # Check proteotypicity
    exp = {"TLFLAVQVQNEEGK"}
    actual = {peps[i] for i in ptyp.nonzero()[0]}
    assert (
        actual == exp
    ), f"Got unexpected proteotypicity: {actual}\nExpected: {exp}"

    assert_valid_grouping(res)


def test_inference_discards_subsets(inference_method):
    """
    When proteins are a strict subset of ofthers they should not be included.
    """
    mat, peps, prots = build_sparse_graph(
        pl.from_records(
            list(
                {
                    "APEPTIDEK": list("AB"),
                    "BPEPTIDEK": list("A"),
                    "FINGBAR": list("A"),
                    "FOOBAR": list("AC"),
                    "BARBAZ": list("C"),
                }.items()
            ),
            orient="row",
            schema={
                "sequence": pl.String,
                "proteins": pl.List(pl.String),
            },
        )
    )

    res, _ = inference_method(mat)

    logger.info("Got result: %s", res)

    # Only A and C have unique evidence; parsimony dictates B is discarded
    exp = [set("A"), set("C")]
    actual = sorted(
        list({prots[k] for k in ks} for ks, _ in res), key=lambda ps: min(ps)
    )
    assert actual == exp, f"Got unexpected groups: {actual}\nExpected: {exp}"

    assert_valid_grouping(res)


@pytest.mark.parametrize("dtype", [bool, int, float])
def test_proteotypicity_within_one_group(inference_method, dtype):
    """Peptides shared only within one protein group are proteotypic."""
    mat = csr_array([[1, 1], [1, 1]], dtype=dtype)

    groups, proteotypic = inference_method(mat)

    assert normalized_groups(groups) == [([0, 1], [0, 1])]
    np.testing.assert_array_equal(proteotypic, [True, True])


def test_inference_proteotypicity(inference_method):
    mat, peps, prots = build_sparse_graph(
        pl.from_records(
            list(
                {
                    "APEPTIDEK": list("AB"),
                    "BPEPTIDEK": list("A"),
                    "VATVSLPR": list("A"),
                    "FIZZBUZZ": list("B"),
                }.items()
            ),
            orient="row",
            schema={
                "sequence": pl.String,
                "proteins": pl.List(pl.String),
            },
        )
    )

    logger.info("Prots: %s", prots)
    logger.info("Peps: %s", peps)

    result, proteotypic = inference_method(mat, np.ones(len(peps)))
    logger.info("%s %s", result, proteotypic)

    # Convert to expected format
    inferred = [
        (set(map(prots.__getitem__, ks)), set(map(peps.__getitem__, vs)))
        for ks, vs in result
    ]

    logger.info("Got inference result: %s", inferred)
    logger.info("Proteotypicity: %s", list(zip(peps, proteotypic)))

    exp = [
        (set("A"), set(["APEPTIDEK", "BPEPTIDEK", "VATVSLPR"])),
        (set("B"), set(["FIZZBUZZ"])),
    ]
    assert (
        sorted(inferred, key=lambda grp: min(grp[0])) == exp
    ), f"Did not get expected grouping result!"

    exp = {"BPEPTIDEK", "VATVSLPR", "FIZZBUZZ"}
    exp = np.array(list(map(exp.__contains__, peps)))
    np.testing.assert_array_equal(
        proteotypic, exp, f"Wrong proteotypicity! Expected: {exp}"
    )

    assert_valid_grouping(inferred)


def test_inference_proteotypicity_with_exclusion(inference_method):
    """
    Test a situation where a peptide is shared only with an excluded protein
    """

    # This is as above, but with a third protein "C" which is excluded
    # from all groups, and thus shouldn't affect proteotypicity.
    mat, peps, prots = build_sparse_graph(
        pl.from_records(
            list(
                {
                    "APEPTIDEK": list("AB"),
                    "BPEPTIDEK": list("AC"),
                    "VATVSLPR": list("A"),
                    "FIZZBUZZ": list("B"),
                }.items()
            ),
            orient="row",
            schema={
                "sequence": pl.String,
                "proteins": pl.List(pl.String),
            },
        )
    )

    logger.info("Prots: %s", prots)
    logger.info("Peps: %s", peps)

    result, proteotypic = inference_method(mat, np.ones(len(peps)))
    logger.info("%s %s", result, proteotypic)

    # Convert to expected format
    inferred = [
        (set(map(prots.__getitem__, ks)), set(map(peps.__getitem__, vs)))
        for ks, vs in result
    ]

    logger.info("Got inference result: %s", inferred)
    logger.info("Proteotypicity: %s", list(zip(peps, proteotypic)))

    exp = [
        (set("A"), set(["APEPTIDEK", "BPEPTIDEK", "VATVSLPR"])),
        (set("B"), set(["FIZZBUZZ"])),
    ]
    assert (
        sorted(inferred, key=lambda grp: min(grp[0])) == exp
    ), f"Did not get expected grouping result!"

    exp = {"BPEPTIDEK", "VATVSLPR", "FIZZBUZZ"}
    exp = np.array(list(map(exp.__contains__, peps)))
    np.testing.assert_array_equal(
        proteotypic, exp, f"Wrong proteotypicity! Expected: {exp}"
    )

    assert_valid_grouping(inferred)


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param([1], id="short"),
        pytest.param([1, 2, 3], id="long"),
        pytest.param([[1], [2]], id="column"),
        pytest.param([1, 0], id="zero"),
        pytest.param([1, -1], id="negative"),
        pytest.param([1, np.nan], id="nan"),
        pytest.param([1, np.inf], id="infinite"),
    ],
)
def test_infer_conncomp_invalid_weights(weights):
    mat = csr_array([[1, 1], [0, 1]])
    with pytest.raises(ValueError, match="[Ww]eights"):
        infer_sparse_conncomp(mat, weights=weights)


@pytest.mark.parametrize(
    "data, indices",
    [
        pytest.param([1, 1, 1], [1, 0, 1], id="unsorted"),
        pytest.param([1, 1, 1], [0, 0, 1], id="duplicate"),
        pytest.param([1, 0, 1], [0, 1, 1], id="explicit-zero"),
    ],
)
def test_infer_conncomp_preserves_csr_storage(data, indices):
    mat = csr_array((data, indices, [0, 2, 3]), shape=(2, 2))
    original = mat.copy()

    infer_sparse_conncomp(mat)

    np.testing.assert_array_equal(mat.data, original.data)
    np.testing.assert_array_equal(mat.indices, original.indices)
    np.testing.assert_array_equal(mat.indptr, original.indptr)


@pytest.mark.parametrize(
    "input_form, infer_form, parallel_kwargs, warns",
    [
        ("csr", None, None, False),
        ("csc", None, None, True),
        ("coo", None, None, True),
        ("csr", "csc", None, True),
        ("csc", "csc", None, True),
        ("csc", "csr", None, False),
        ("csr", "csc", {"n_jobs": 1}, False),
    ],
)
def test_infer_conncomp_format_warning(
    caplog, input_form, infer_form, parallel_kwargs, warns
):
    mat = csr_array([[1, 1], [0, 1]]).asformat(input_form)
    with caplog.at_level(logging.WARNING, logger="proffer.infer"):
        infer_sparse_conncomp(
            mat, infer_form=infer_form, parallel_kwargs=parallel_kwargs
        )

    messages = [m for m in caplog.messages if "Numba inference uses CSR" in m]
    assert len(messages) == int(warns)
    if warns:
        assert (infer_form or input_form) in messages[0]


@pytest.mark.parametrize(
    "parallel_kwargs",
    [
        dict(n_jobs=1),
        dict(backend="threading"),
        dict(verbose=10),
    ],
)
def test_infer_conncomp_parallel_kwargs(dataset, parallel_kwargs):
    """
    Test various `parallel_kwargs` arguments.
    Note that this isn't exposed in the main `infer` function,
    but is useful for e.g. debugging.
    """
    mat, peps, prots = build_sparse_graph(dataset)

    grps, proteotypic = infer_sparse_conncomp(
        mat, parallel_kwargs=parallel_kwargs
    )

    assert_valid_grouping(grps, n_peps=len(peps))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(peptide_column=pl.col("sequence")),
        dict(protein_column=pl.col("proteins")),
    ],
)
def test_infer_end_to_end(dataset, kwargs, component_parallel_kwargs):
    """
    Test running inference end-to-end on a Polars frame.
    """
    res = infer(dataset, parallel_kwargs=component_parallel_kwargs, **kwargs)

    if isinstance(dataset, pl.LazyFrame):
        dataset = dataset.collect()

    assert_valid_grouping_table(
        res,
        peptides=dataset.select(
            kwargs.get("peptide_column", "sequence"),
        )
        .to_series()
        .unique(),
    )


@pytest.mark.parametrize(
    "heuristic_kwargs",
    [
        dict(),
        dict(
            heuristic="qvalue",
            qvalue_column="qvalue",
        ),
        dict(
            heuristic="nsp",
            errprob_column="errprob",
        ),
        dict(weight_column=1 - pl.col("qvalue").log1p()),
    ],
)
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(peptide_column=pl.col("sequence")),
        dict(protein_column=pl.col("proteins")),
    ],
)
def test_infer_reannotate(real_dataset, fasta_path, heuristic_kwargs, kwargs):
    """
    Test that we can reannotate with a fasta stored as bytes.
    """
    reference_res = infer(
        real_dataset, reannotate=False, **heuristic_kwargs, **kwargs
    )

    res = infer(
        real_dataset,
        reannotate=True,
        fasta_uri=fasta_path,
        **heuristic_kwargs,
        **kwargs,
    )

    if isinstance(real_dataset, pl.LazyFrame):
        real_dataset = real_dataset.collect()

    assert_valid_grouping_table(
        res,
        peptides=real_dataset.select(
            "sequence",
        )
        .to_series()
        .unique(),
    )

    assert (
        res.select(pl.len()).item() == reference_res.select(pl.len()).item()
    ), "Got different number of rows with reannotation!"
    # assert res.select(pl.col("protein_group").list.join(";").n_unique()).item() == reference_res.select(pl.col("protein_group").list.join(";").n_unique()).item(), "Got different number of protein groups with reannotation!"

    for c in ["protein_group", "all_proteins"]:
        assert (
            res.select(
                pl.col(c).explode(),
            )
            .unique()
            .filter(
                ~pl.col(c).str.starts_with(">reann_"),
            )
            .to_series()
            .len()
            == 0
        ), f"Found not-reannotated protein ID in {c}!"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(peptide_column=pl.col("sequence")),
        dict(protein_column=pl.col("proteins")),
    ],
)
def test_infer_reannotate_bytes(real_dataset, fasta_bytes, kwargs):
    """
    Test that we can reannotate with a fasta stored as bytes.
    """
    reference_res = infer(real_dataset, reannotate=False, **kwargs)

    res = infer(
        real_dataset, reannotate=True, fasta_bytes=fasta_bytes, **kwargs
    )

    if isinstance(real_dataset, pl.LazyFrame):
        real_dataset = real_dataset.collect()

    assert_valid_grouping_table(
        res,
        peptides=real_dataset.select(
            "sequence",
        )
        .to_series()
        .unique(),
    )

    assert (
        res.select(pl.len()).item() == reference_res.select(pl.len()).item()
    ), "Got different number of rows with reannotation!"
    # assert res.select(pl.col("protein_group").list.join(";").n_unique()).item() == reference_res.select(pl.col("protein_group").list.join(";").n_unique()).item(), "Got different number of protein groups with reannotation!"

    for c in ["protein_group", "all_proteins"]:
        assert (
            res.select(
                pl.col(c).explode(),
            )
            .unique()
            .filter(
                ~pl.col(c).str.starts_with(">reann_"),
            )
            .to_series()
            .len()
            == 0
        ), f"Found not-reannotated protein ID in {c}!"


@pytest.mark.parametrize(
    "kwargs",
    [
        # Missing FASTA
        dict(reannotate=True),
    ],
)
def test_infer_invalid_reannotate(real_dataset, kwargs):
    with pytest.raises(ValueError):
        infer(real_dataset, **kwargs)


def test_infer_invalid_reannotate_kwargs(
    real_dataset, invalid_reannotate_kwargs
):
    with pytest.raises(ValueError):
        infer(
            real_dataset,
            reannotate=True,
            reannotate_kwargs=invalid_reannotate_kwargs,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(errprob_column="PEP"),
        dict(errprob_column=pl.col("PEP")),
    ],
)
def test_infer_nsp_heuristic(kwargs):
    """
    Test that inference on peptides with posterior error probabilities functions as expected.
    """
    pep_a = {"sequence": "APEPTIDEK", "PEP": 0.01}
    pep_b = {"sequence": "BPEPTIDEK", "PEP": 0.5}
    pep_c = {"sequence": "FIZZBUZZ", "PEP": 0.75}
    pep_d = {"sequence": "BUZZBUZZ", "PEP": 0.75}

    # Now set up a situation where the heurstic matters.
    # A has more peptides, but B has the highest NSP.
    # NSP(A) == (1 - 0.5) + (1 - 0.75) + (1 - 0.75)  == 1.00
    # NSP(B) == (1 - 0.01) + (1 - 0.5)               == 1.49
    edges = [
        (pep_b, "A"),
        (pep_c, "A"),
        (pep_d, "A"),
        (pep_a, "B"),
        (pep_b, "B"),
    ]

    edges = pl.from_records(
        edges,
        orient="row",
        schema=("peptide", "proteins"),
    ).unnest("peptide")

    tbl = edges_to_peptides(edges)

    inferred = infer(tbl, heuristic="nsp", **kwargs)

    logger.info("Got result: %s", inferred)

    assert_valid_grouping_table(inferred)

    assert set(map(tuple, inferred.get_column("protein_group"))) == {
        ("A",),
        ("B",),
    }

    assert inferred.select("peptide", "protein_group").sort(
        "peptide"
    ).rows() == [
        ("APEPTIDEK", ["B"]),
        ("BPEPTIDEK", ["B"]),
        ("BUZZBUZZ", ["A"]),
        ("FIZZBUZZ", ["A"]),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(errprob_column="PEP"),
        dict(errprob_column=pl.col("PEP")),
    ],
)
def test_infer_errprob_heuristic(kwargs):
    """
    Test that inference on peptides with posterior error probabilities functions as expected.
    """
    pep_a = {"sequence": "APEPTIDEK", "PEP": 0.005}
    pep_b = {"sequence": "BPEPTIDEK", "PEP": 0.05}
    pep_c = {"sequence": "FIZZBUZZ", "PEP": 0.01}
    pep_d = {"sequence": "BUZZBUZZ", "PEP": 0.01}

    # Now set up a situation where the heuristic matters.
    # A has more peptides, but B has the lowest PEP.
    edges = [
        (pep_b, "A"),
        (pep_c, "A"),
        (pep_d, "A"),
        (pep_a, "B"),
        (pep_b, "B"),
    ]

    edges = pl.from_records(
        edges,
        orient="row",
        schema=("peptide", "proteins"),
    ).unnest("peptide")

    tbl = edges_to_peptides(edges)

    inferred = infer(tbl, heuristic="errprob", **kwargs)

    logger.info("Got result: %s", inferred)

    assert_valid_grouping_table(inferred)

    assert set(map(tuple, inferred.get_column("protein_group"))) == {
        ("A",),
        ("B",),
    }

    assert inferred.select("peptide", "protein_group").sort(
        "peptide"
    ).rows() == [
        ("APEPTIDEK", ["B"]),
        ("BPEPTIDEK", ["B"]),
        ("BUZZBUZZ", ["A"]),
        ("FIZZBUZZ", ["A"]),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(qvalue_column="q-value"),
        dict(qvalue_column=pl.col("q-value")),
    ],
)
def test_infer_qvalue_heuristic(kwargs):
    """
    Test that inference on peptides with q-values functions as expected.
    """
    pep_a = {"sequence": "APEPTIDEK", "q-value": 0.005}
    pep_b = {"sequence": "BPEPTIDEK", "q-value": 0.05}
    pep_c = {"sequence": "FIZZBUZZ", "q-value": 0.01}
    pep_d = {"sequence": "BUZZBUZZ", "q-value": 0.01}

    # Now set up a situation where the heuristic matters.
    # A has more peptides, but B has the lowest q-value.
    edges = [
        (pep_b, "A"),
        (pep_c, "A"),
        (pep_d, "A"),
        (pep_a, "B"),
        (pep_b, "B"),
    ]

    edges = pl.from_records(
        edges,
        orient="row",
        schema=("peptide", "proteins"),
    ).unnest("peptide")

    tbl = edges_to_peptides(edges)

    inferred = infer(tbl, heuristic="qvalue", **kwargs)

    logger.info("Got result: %s", inferred)

    assert_valid_grouping_table(inferred)

    assert set(map(tuple, inferred.get_column("protein_group"))) == {
        ("A",),
        ("B",),
    }

    assert inferred.select("peptide", "protein_group").sort(
        "peptide"
    ).rows() == [
        ("APEPTIDEK", ["B"]),
        ("BPEPTIDEK", ["B"]),
        ("BUZZBUZZ", ["A"]),
        ("FIZZBUZZ", ["A"]),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(weight_column="weight"),
        dict(weight_column=pl.col("weight")),
    ],
)
@pytest.mark.parametrize("use_max_weight", [True, False])
def test_infer_custom_heuristic(use_max_weight, kwargs):
    """
    Test that inference on peptides with custom weights behaves as expected.
    """
    pep_a = {"sequence": "APEPTIDEK", "weight": 100}
    pep_b = {"sequence": "BPEPTIDEK", "weight": 1}
    pep_c = {"sequence": "FIZZBUZZ", "weight": 10}
    pep_d = {"sequence": "BUZZBUZZ", "weight": 10}

    # Now set up a situation where the heuristic matters.
    # A has more peptides, but B has the largest weight.
    # Note this holds for both sum and max!
    edges = [
        (pep_b, "A"),
        (pep_c, "A"),
        (pep_d, "A"),
        (pep_a, "B"),
        (pep_b, "B"),
    ]

    edges = pl.from_records(
        edges,
        orient="row",
        schema=("peptide", "proteins"),
    ).unnest("peptide")

    tbl = edges_to_peptides(edges)

    inferred = infer(tbl, use_max_weight=use_max_weight, **kwargs)

    logger.info("Got result: %s", inferred)

    assert_valid_grouping_table(inferred)

    assert set(map(tuple, inferred.get_column("protein_group"))) == {
        ("A",),
        ("B",),
    }

    assert inferred.select("peptide", "protein_group").sort(
        "peptide"
    ).rows() == [
        ("APEPTIDEK", ["B"]),
        ("BPEPTIDEK", ["B"]),
        ("BUZZBUZZ", ["A"]),
        ("FIZZBUZZ", ["A"]),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(heuristic="nsp"),
        dict(heuristic="errprob"),
        dict(heuristic="qvalue"),
        dict(heuristic="__does_not_exist"),
    ],
)
def test_infer_invalid_heuristics(dataset, kwargs):
    """
    Test that an error occurs when incorrectly specifying a heuristic.
    """
    with pytest.raises(ValueError):
        infer(dataset, **kwargs)


def test_benchmark_infer_sparse_graph_mock(
    benchmark, inference_method, benchmark_mock_peptides, sparray_fmt
):
    """
    Benchmark running inference on a sparse matrix.

    Note that we try all combinations of format in finding connected components and in
    inference through the combination of the sparray_fmt and inference_method fixtures.
    """
    mat, _, _ = build_sparse_graph(benchmark_mock_peptides)
    mat = to_canonical(mat, sparray_fmt)

    result = benchmark(inference_method, mat)


def test_benchmark_infer_sparse_graph_real(
    benchmark,
    inference_method,
    benchmark_real_precursors,
    sparray_fmt,
):
    """
    Benchmark running inference on a sparse matrix.

    Note that we try all combinations of format in finding connected components and in
    inference through the combination of the sparray_fmt and inference_method fixtures.
    """
    mat, _, _ = build_sparse_graph(benchmark_real_precursors)
    mat = to_canonical(mat, sparray_fmt)

    result = benchmark(inference_method, mat)


def test_benchmark_compute_proteotypicity_mock(
    benchmark, benchmark_mock_peptides
):
    """
    Benchmark only the proteotypicity calculation.
    """

    mat, _, _ = build_sparse_graph(benchmark_mock_peptides)

    assignment, _ = infer_sparse_conncomp(mat)

    result = benchmark(compute_proteotypicity, mat, assignment)


def test_benchmark_compute_proteotypicity_real(
    benchmark, benchmark_real_precursors
):
    """
    Benchmark only the proteotypicity calculation.
    """

    mat, _, _ = build_sparse_graph(benchmark_real_precursors)

    assignment, _ = infer_sparse_conncomp(mat)

    result = benchmark(compute_proteotypicity, mat, assignment)


@pytest.mark.parametrize(
    "heuristic",
    [
        "len",
        "nsp",
        "errprob",
        "qvalue",
    ],
)
def test_benchmark_infer_end_to_end_real(
    benchmark,
    benchmark_real_precursors,
    heuristic,
    component_parallel_kwargs,
):
    """
    Benchmark running inference on a sparse matrix.

    Note that we try all combinations of format in finding connected components and in
    inference through the combination of the sparray_fmt and inference_method fixtures.
    """
    result = benchmark(
        infer,
        benchmark_real_precursors,
        heuristic=heuristic,
        parallel_kwargs=component_parallel_kwargs,
        errprob_column="errprob",
        qvalue_column="qvalue",
    )
