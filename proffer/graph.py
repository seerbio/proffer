"""
Utilities for building and manipulating sparse-matrix representations of peptide-protein graphs
"""

import logging as _logging
from itertools import chain as _chain
from typing import (
    Iterator as _Iterator,
    Tuple as _Tuple,
    Union as _Union,
)

import numpy as _np
import polars as _pl
from scipy.sparse import (
    block_array as _block_array,
    csr_array as _csr_array,
    sparray as _sparray,
)
from scipy.sparse.csgraph import connected_components as _connected_components

_logger = _logging.getLogger(__name__)


def edges_to_peptides(
    edges_table: _Union[_pl.DataFrame, _pl.LazyFrame],
    peptide_column: _Union[str, _pl.Expr] = "sequence",
    protein_column: _Union[str, _pl.Expr] = "proteins",
) -> _pl.LazyFrame:
    """
    Convert a table with a row per peptide-protein edge into a table with a row per peptide

    The returned frame is suitable for use by :py:func:`build_sparse_graph`.

    **Note:** All columns of the provided frame will be preserved, but only a single arbitrary value
    will be preserved for each peptide. In most cases, callers should take care to ensure that the set
    of provided columns has only a single value for each peptide!

    Parameters
    ----------
    edges_table
            A table with a single row per edge.
    peptide_column
            a column name or ``Expr`` whose value is the unique identifier of the peptide
    protein_column
            a column name or ``Expr``  whose value is the unique identifier of the protein

    Returns
    -------
    out : polars.LazyFrame
        Table with a single row per peptide, with proteins in a list-valued column.
    """
    if isinstance(edges_table, _pl.DataFrame):
        _tbl = edges_table.lazy()
    else:
        _tbl = edges_table

    if not isinstance(protein_column, _pl.Expr):
        protein_column = _pl.col(protein_column)

    prot_colname = next(
        iter(_tbl.lazy().select(protein_column).collect_schema())
    )

    return _tbl.group_by(peptide_column).agg(
        protein_column.unique(),
        _pl.exclude(prot_colname).first(),
    )


def build_sparse_graph(
    peptides_table: _Union[_pl.DataFrame, _pl.LazyFrame],
    peptide_column: _Union[str, _pl.Expr] = "sequence",
    protein_column: _Union[str, _pl.Expr] = "proteins",
) -> tuple[_csr_array, list, list]:
    """
    Construct a CSR-formatted sparse matrix from the given peptide-to-protein graph, represented as a table with
    a row per peptide and a list-valued column specifying protein identifiers.
    Each row of the returned matrix represents a peptide and each column represents a protein, with ``True`` values
    representing an edge. The returned lists of proteins and peptides specify the order of rows/columns.

    Sparse matrix construction is adapted from `geomcover <https://github.com/peekxc/geomcover/blob/master/src/geomcover/io.py>`_
    under Apache 2.0 license.

    Parameters
    ----------
    peptides_table
        A table with a single row per peptide
    peptide_column
        a column name or ``Expr`` whose value is a unique identifier for each peptide
    protein_column
        a column name or ``Expr`` whose value is the set of protein identifiers associated with each peptide

    Returns
    -------
    csr_array
        the sparse matrix encoding of the peptide-protein graph
    peptides
        a list of peptide objects with the same indices as rows of the matrix
    proteins
        a list of protein objects with the same indices as columns of the matrix
    """
    if isinstance(peptides_table, _pl.DataFrame):
        _tbl = peptides_table.lazy()
    else:
        _tbl = peptides_table

    _tbl = _tbl.select(
        peptide_column,
        (
            protein_column
            if isinstance(protein_column, _pl.Expr)
            else _pl.col(protein_column)
        ).list.unique(),  # Ensure we don't get duplicated values
    )
    _schema = _tbl.collect_schema()
    _logger.debug("Resolved schema for peptides table: %s", _schema)

    _prot_typ = _schema[_schema.names()[1]]
    assert (
        _prot_typ == _pl.List
    ), f"Proteins column is not list-valued! Got: {_prot_typ}"

    # Generate deterministic ordering for peptides and proteins (independent of PYTHONHASHSEED)
    peps_ordered = sorted(
        _tbl.collect().rows(),
        key=lambda r: r[0]["__sequence"] if isinstance(r[0], dict) else r[0],
    )

    # Generate ordering for proteins
    all_prots = set(_chain(*(ps for _, ps in peps_ordered)))
    prots_ordered = sorted(all_prots)
    prot_idxs = {p: i for i, p in enumerate(prots_ordered)}

    # First, set up index pointers for each row. The number of required entries in each row
    # is equal to the number of proteins for that row's peptide.
    indptr = _np.zeros(len(peps_ordered) + 1, dtype=_np.uint32)
    indptr[1:] = [len(prots) for pep, prots in peps_ordered]
    _np.cumsum(indptr, out=indptr)
    n_elems = indptr[-1]

    assert n_elems > 0, "No edges found in the graph!"

    # Use the index pointers to store the weights (data) and column indices for each edge
    # Speedy alternative to np.concatenate([list(s) for s in S])
    indices = _np.empty(n_elems, dtype=_np.int64)
    for (pep, prots), i, j in zip(
        peps_ordered, indptr[:-1], indptr[1:], strict=True
    ):
        indices[i:j] = _np.fromiter(
            map(prot_idxs.__getitem__, prots), count=j - i, dtype=_np.int64
        )
        indices[i:j].sort()

    n = _np.max(indices) + 1
    assert n == len(all_prots)  # sanity check

    data = _np.ones(n_elems, dtype=bool)

    result = _csr_array(
        (data, indices, indptr), shape=(_np.size(indptr) - 1, n), dtype=bool
    )

    return (
        result,
        [p for p, _ in peps_ordered],
        prots_ordered,
    )


def get_connected_components(
    input_matrix: _sparray,
) -> tuple[int, _np.ndarray, _np.ndarray]:
    """
    Label connected components of a bipartite graph.

    Adapted from `scikit-network <https://github.com/sknetwork-team/scikit-network/blob/master/sknetwork/utils/format.py>`_
    under BSD License.

    Parameters
    ----------
    input_matrix
        Input matrix biadjacency matrix of the graph.

    Returns
    -------
    n_comp
        The number of connected components.
    row_labels
        Connected component of each row node.
    col_labels
        Connected component of each column node.
    """
    if len(input_matrix.nonzero()) == 0:
        raise ValueError("The graph is empty (no edge).")

    n_rows, n_cols = input_matrix.shape

    # Rows and columns are concatenated (rows first).
    adjacency = _bipartite2undirected(input_matrix)

    n_comp, labels = _connected_components(
        adjacency, directed=False, return_labels=True
    )

    return n_comp, labels[:n_rows], labels[n_rows:]


def iter_connected_components(
    input_matrix: _sparray,
) -> _Iterator[_Tuple[_sparray, _np.ndarray, _np.ndarray]]:
    """
    Returns an iterator over connected components of a bipartite graph.
    Each item in the iterator is a tuple of a sparse matrix encoding of the
    subgraph, and two arrays with the row and column indices of the row/column
    nodes in the full matrix.
    """
    n, row_labels, col_labels = get_connected_components(input_matrix)

    row_order = _np.argsort(row_labels, kind="stable")
    row_splits = _np.zeros(n + 1, dtype=_np.int64)
    _np.cumsum(_np.bincount(row_labels, minlength=n), out=row_splits[1:])

    col_order = _np.argsort(col_labels, kind="stable")
    col_splits = _np.zeros(n + 1, dtype=_np.int64)
    _np.cumsum(_np.bincount(col_labels, minlength=n), out=col_splits[1:])

    for c in range(n):
        rows = row_order[row_splits[c] : row_splits[c + 1]]
        cols = col_order[col_splits[c] : col_splits[c + 1]]

        yield (
            input_matrix[rows, :][
                :, cols
            ],  # Double slicing seems necessary due to quirks of sparray?
            rows,
            cols,
        )


def _bipartite2undirected(biadjacency: _sparray) -> _sparray:
    """Adjacency matrix of a bigraph defined by its biadjacency matrix.

    The returned adjacency matrix is:

    :math:`A  = \\begin{bmatrix} 0 & B \\\\ B^T & 0 \\end{bmatrix}`

    where :math:`B` is the biadjacency matrix of the bipartite graph.

    Adapted from [`scikit-network`](https://github.com/sknetwork-team/scikit-network/blob/master/sknetwork/utils/format.py)
    under BSD License.

    Parameters
    ----------
    biadjacency:
        Biadjacency matrix of the graph.

    Returns
    -------
    adjacency :
        Adjacency matrix (same format as input).
    """
    return _block_array([[None, biadjacency], [biadjacency.T, None]])


def to_canonical(
    A: _sparray, form: str = "csc", copy: bool = False
) -> _sparray:
    """
    Converts a sparse array into a supplied form, guaranteeing canonical format.

    This function converts a given SciPy sparse array into a canonical form respecting :py:func:`has_canonical_format`.
    Here, a sparse array `A` is said to be in *canonical form* if all of the properties below hold (where relevent):

        1. Indices are sorted in non-descending order, where eligible.
        2. Zero entries are removed.
        3. Duplicate entries are merged (via summation).
        4. Padding between strides is pruned.

    If `A` is in canonical format to begin with, it is returned unmodified. Otherwise, `A` is modified in-place
    and its reference is returned, unless ``copy=False``.

    Copied from `geomcover <https://github.com/peekxc/geomcover/blob/master/src/geomcover/io.py>`_
    under Apache 2.0 license.

    Parameters:
        A
            sparse array
        form
            target form to convert `A`, such as "csc", "csr", "coo", etc.
        copy
            whether to return a copy of array. By default, `A` is modified by reference.

    Returns:
        sparse array in canonical form.
    """
    assert isinstance(form, str) and form.lower() in {'csc', 'csr', 'lil', 'dok', 'coo'}, f"Invalid form '{form}'; must be a format supported by SciPy."  # fmt: skip
    A = getattr(A, "to" + form)()
    if hasattr(A, "has_sorted_indices"):
        ## https://stackoverflow.com/questions/28428063/what-does-csr-matrix-sort-indices-do
        A.has_sorted_indices = False
    for clean_op in [
        "sort_indices",
        "eliminate_zeros",
        "sum_duplicates",
        "prune",
    ]:
        if hasattr(A, clean_op):
            getattr(A, clean_op)()
    assert (
        A.has_canonical_format
    ), "Failed to convert sparse matrix to canonical form"
    return A.copy() if copy else A
