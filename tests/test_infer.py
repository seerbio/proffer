from functools import reduce
import logging

import numpy
import numpy as np
import pytest
from scipy.sparse import block_diag

from proffer.graph import build_sparse_graph, to_canonical
from proffer.infer import *

logger = logging.getLogger(__name__)


def assert_valid_grouping(result):
    """
    Asserts that `result` is a valid grouping.
    """
    assert all(list(ps) for ps, _ in result), "Some protein sets are empty!"
    assert all(list(ps) for _, ps in result), "Some peptide sets are empty!"

    for i in range(len(result)):
        for j in range(i):
            assert all(
                p not in result[j][0] for p in result[i][0]
            ), "Some proteins were shared!"
            assert all(
                p not in result[j][1] for p in result[i][1]
            ), "Some peptides were shared!"


def test_infer_sparse_graph(dataset):
    """
    Test that inference performs as expected on a variety of datasets
    """
    mat, *_ = build_sparse_graph(dataset)

    grps, proteotypic = infer_sparse_graph(mat, np.ones(mat.shape[0]))

    assert_valid_grouping(grps)


def test_infer_sparse_graph_single_component(connected_component):
    """
    Test inference on a single component
    """
    mat, *_ = build_sparse_graph(connected_component)

    grps, proteotypic = infer_sparse_graph(mat, np.ones(mat.shape[0]))

    assert_valid_grouping(grps)

    # TODO: this shouldn't hold in general!!
    assert (
        len(grps) == 1
    ), "Got multiple groups from a single connected component!"


def test_infer_sparse_graph_fully_connected(fully_connected):
    """
    Test inference on a single fully-connected component returns a single group with all peptides/proteins.
    """
    mat, *_ = build_sparse_graph(fully_connected)

    grps, proteotypic = infer_sparse_graph(mat, np.ones(mat.shape[0]))

    assert_valid_grouping(grps)

    assert (
        len(grps) == 1
    ), "Got multiple groups from a single fully-connected component!"

    (grp,) = grps

    np.testing.assert_array_equal(grp[1], list(range(mat.shape[1])))
    np.testing.assert_array_equal(grp[0], list(range(mat.shape[1])))


def test_infer_sparse_graph_union_of_components_gives_union_of_groups(
    connected_component, connected_component2, sparray_fmt
):
    """
    Test that separate inference on components matches the result of combined inference.
    """
    if sparray_fmt in {"coo", "lil", "dok"}:
        pytest.skip(f"Unsupported sparray format: {sparray_fmt}")

    mats = list(
        map(
            lambda ds: build_sparse_graph(ds)[0],
            [connected_component, connected_component2],
        )
    )
    ress = list(
        map(lambda mat: infer_sparse_graph(mat, np.ones(mat.shape[0])), mats)
    )

    logger.info("Got separate inferences: %s", ress)

    def union_inference(*infs):
        _, _, grps = reduce(
            lambda a, b: (
                (i := a[0]) + sum(len(ks) for ks, _ in b),
                (j := a[1]) + sum(len(vs) for _, vs in b),
                a[2]
                + [({k + i for k in ks}, {v + j for v in vs}) for ks, vs in b],
            ),
            [grps for grps, _ in infs],
            (0, 0, []),
        )
        ptyp = reduce(list.__add__, [list(ptyp) for _, ptyp in infs], [])
        return (grps, ptyp)

    union = union_inference(*ress)

    logger.info("Got union: %s", union)

    diag = block_diag(mats)
    diag = to_canonical(diag, sparray_fmt)
    res = infer_sparse_graph(
        diag, weights=np.ones(sum([mat.shape[0] for mat in mats]))
    )

    logger.info("Got combined inference: %s", res)

    # Normalize results
    union_grps = sorted(union[0], key=lambda p: next(iter(p[0])))
    res_grps = sorted(res[0], key=lambda p: next(iter(p[0])))
    res_grps = [(set(ks), set(vs)) for ks, vs in res_grps]

    assert union_grps == res_grps, "Groups mismatch!"
    np.testing.assert_array_equal(union[1], res[1], "Proteotypicity mismatch!")


# TODO: test subset behavior


# TODO: test sameset behavior
