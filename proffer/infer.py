"""
`proffer.infer` -- protein inference algorithm
"""

import logging as _logging
from typing import (
    Iterable as _Iterable,
    List as _List,
    Literal as _Literal,
    Optional as _Optional,
    Tuple as _Tuple,
    Union as _Union,
)

from joblib import Parallel, delayed
from numba import njit as _njit, prange as _prange
import numpy as _np
import numpy as np
import polars as _pl
from scipy.sparse import (
    csc_array as _csc_array,
    csr_array as _csr_array,
    sparray as _sparray,
)

from .graph import (
    build_sparse_graph as _build_sparse_graph,
    get_connected_components as _get_connected_components,
    iter_connected_components as _iter_connected_components,
    to_canonical as _to_canonical,
)
from .reannotate import reannotate as _reannotate

_logger = _logging.getLogger(__name__)


def infer(
    peptides_table: _Union[_pl.DataFrame, _pl.LazyFrame],
    peptide_column: _Union[str, _pl.Expr] = "sequence",
    protein_column: _Union[str, _pl.Expr] = "proteins",
    heuristic: _Literal[
        None, "len", "nsp", "errprob", "qvalue"  # noqa: F821
    ] = None,
    errprob_column: _Union[None, str, _pl.Expr] = None,
    qvalue_column: _Union[None, str, _pl.Expr] = None,
    weight_column: _Union[None, str, _pl.Expr] = None,
    use_max_weight: _Optional[bool] = None,
    reannotate: _Optional[bool] = False,
    fasta_uri: _Optional[str] = None,
    fasta_bytes: _Optional[bytes] = None,
    reannotate_kwargs: _Optional[dict] = None,
    parallel_kwargs: _Optional[dict] = None,
) -> _pl.DataFrame:
    """
    Perform inference on a table of peptides

    Parameters
    ----------
    peptides_table : DataFrame | LazyFrame
        A Polars frame with a single row per peptide
    peptide_column : str | Expr
        A column name or ``Expr`` whose value is a unique identifier for each peptide
    protein_column : str | Expr, optional
        A column name or ``Expr`` whose value is the set of protein identifiers associated with each peptide.
        Ignored if ``reannotate`` is ``True``.
    heuristic : str, optional
        The name of a built-in heuristic (one of ``{"len", "nsp", "errprob", "qvalue"}``), or ``None``. Ignored if
        ``weight_column`` is specified. When neither ``heuristic`` nor ``weight_column`` is specified (or if both
        ore ``None``) the default ``"len"`` will be used.
    errprob_column : str | Expr, optional
        A column name or ``Expr`` whose value is peptide posterior error probability (PEP). Required when
        heuristic is one of ``{"nsp", "errprob"}``.
    qvalue_column : str | Expr, optional
        A column name or ``Expr`` whose value is peptide q-value. Required when heuristic is ``"qvalue"``.
    weight_column : str | Expr, optional
        A column name or ``Expr`` giving peptide weights. All values must be finite and positive.
    use_max_weight : bool, optional
        `True` if weights should be summed to give protein weights, or ``False`` to use the sum.
        Ignored unless ``weight_column`` is specified.
    reannotate : bool, optional
        If ``True``, use the specified FASTA to determine protein IDs for each peptide.
        When enabled, the `peptide_column` MUST contain peptide sequences! These can contain embedded modification
        strings in parentheses (``()``) or square brackets (``[]``), and terminal information (leading/trailing
        residue (or ``-``) separated by a dot (``.``)), which will be removed before inference.

        See `fasta_uri` and `fasta_bytes` for more information.
    fasta_uri : str, optional
        A URI (as understood by ``fspec``) or a local file path of a FASTA file . Ignored when ``reannotate=False``.
    fasta_bytes : bytes, optional
        Python ``bytes`` of a FASTA file. Ignored when ``reannotate=False`` or `fasta_uri` is specified.
    reannotate_kwargs : dict, optional
        Additional keyword arguments to pass to :py:func:`proffer.reannotate.reannotate`.
        Ignored when ``reannotate=False``.
    parallel_kwargs : dict, optional
        Keyword arguments passed to :py:func:`joblib.Parallel`. This can be used to control the number of
        threads used for parallel inference across connected components of the graph.

    Returns
    -------
    out : polars.DataFrame
        A Polars DataFrame, with the following columns:

        - ``peptide``: Column containing peptide identifiers
        - ``protein_group``: Column containing lists of protein identifiers, specifying each peptide's group
        - ``proteotypic``: Column with boolean proteotypicity for each peptide

        Additionally, when ``reannotate=True``, the following columns are added:

        - ``all_proteins`: Column containing a list of all protein identifiers associated with each peptide
    """
    if weight_column is not None:
        weights_expr = (
            weight_column
            if isinstance(weight_column, _pl.Expr)
            else _pl.col(weight_column)
        )
    else:
        weights_expr, use_max_weight = get_heuristic(
            heuristic,
            errprob_column,
            qvalue_column,
        )

    if reannotate:
        peptides_table = _reannotate(
            peptides_table,
            peptide_column,
            protein_column=protein_column,
            fasta_uri=fasta_uri,
            fasta_bytes=fasta_bytes,
            **(reannotate_kwargs or {}),
        )
        protein_column = "__protein_id"

    if weights_expr is not None:
        if not isinstance(peptide_column, _pl.Expr):
            peptide_column = _pl.col(peptide_column)

        _data = peptides_table.with_columns(
            __peptide=_pl.struct(
                peptide_column.alias("__sequence"),
                weights_expr.alias("__weight"),
            )
        )
        _peptide_column = "__peptide"
    else:
        _data = peptides_table
        _peptide_column = peptide_column

    # Convert the graph to a matrix
    mat, peps, prots = _build_sparse_graph(
        _data,
        peptide_column=_peptide_column,
        protein_column=protein_column,
    )
    _logger.debug(
        "Built sparse graph encoding for %d peptides and %d proteins",
        *mat.shape,
    )

    # Get the peptide weights
    if weights_expr is None:
        weights = None
    else:
        # Unpack peptide-weight structs
        weights = np.array(
            [p["__weight"] for p in peps],
            dtype=_np.float64,
        )
        peps = np.array([p["__sequence"] for p in peps])

    # Run inference
    res, ptyp = infer_sparse_conncomp(
        mat,
        weights,
        use_max_weight=use_max_weight,
        parallel_kwargs=parallel_kwargs,
    )

    res = peptides_group_frame(
        res,
        prots,
        peps,
        ptyp,
    )

    if reannotate:
        res = (
            res.lazy()
            .join(
                _data.select(
                    peptide_column,
                    all_proteins=protein_column,
                ).unique(),
                left_on="peptide",
                right_on=peptide_column,
                how="left",
                validate="m:1",
            )
            .collect()
        )

    return res


def get_heuristic(
    heuristic: _Literal[
        None, "len", "nsp", "errprob", "qvalue"  # noqa: F821
    ] = None,
    errprob_column: _Union[None, str, _pl.Expr] = None,
    qvalue_column: _Union[None, str, _pl.Expr] = None,
) -> _Tuple[_Optional[_pl.Expr], bool]:
    """
    Get the expression and reduction strategy for a heuristic

    Parameters
    ----------
    heuristic : str, optional
        The name of a built-in heuristic (one of ``{"len", "nsp", "errprob", "qvalue"}``), or ``None``.
        When unspecified or ``None`` the default ``"len"`` will be used.
    errprob_column : str | Expr, optional
        A column name or ``Expr`` whose value is peptide posterior error probability (PEP). Required when
        heuristic is one of ``{"nsp", "errprob"}``, otherwise ignored.
    qvalue_column: str | Expr, optional
        A column name or ``Expr`` whose value is peptide *q*-value. Required when heuristic is ``"qvalue"``,
        otherwise ignored.

    Returns
    -------
    weight_expr : polars.Expr
        ``Expr`` giving weights for each peptide row, or ``None`` to use equal weights
    use_max_weight : bool
        ``True`` if weights should be summed to give protein weights, or ``False`` to use the sum.
    """
    if heuristic is None or heuristic == "len":
        return None, False

    elif heuristic in ("nsp", "errprob"):
        if errprob_column is None:
            raise ValueError(
                f'errprob column must be specified for heuristic "{heuristic}"'
            )
        elif not isinstance(errprob_column, _pl.Expr):
            errprob_column = _pl.col(errprob_column)

        _weight_col = 1.0 - errprob_column

        if heuristic == "nsp":
            return _weight_col, False
        elif heuristic == "errprob":
            return _weight_col, True

    elif heuristic == "qvalue":
        if qvalue_column is None:
            raise ValueError(
                f'qvalue column must be specified for heuristic "{heuristic}"'
            )
        elif not isinstance(qvalue_column, _pl.Expr):
            qvalue_column = _pl.col(qvalue_column)

        return 1.0 - qvalue_column, True

    raise ValueError("Unsupported heuristic: " + heuristic)


def peptides_group_frame(
    groups: _List[_Tuple[_Iterable, _Iterable]],
    proteins: _List,
    peptides: _List,
    proteotypic: _np.ndarray,
) -> _pl.DataFrame:
    """
    Convert an index-based grouping result into a Polars DataFrame with a row per peptide

    Parameters
    ----------
    groups :
        List of ``(protein_idxs, peptide_idxs)`` tuples
    proteins :
        List of protein identifiers, corresponding to indices in ``groups``
    peptides :
        List of peptide identifiers, corresponding to indices in ``groups``
    proteotypic :
        Array of peptide proteotypicity flags

    Returns
    -------
    polars.Dataframe
        A Polars DataFrame, with the following columns:

        - ``peptide``: Column containing peptide identifiers
        - ``protein_group``: Column containing lists of protein identifiers, specifying each peptide's group
        - ``proteotypic``: Column with boolean proteotypicity for each peptide
    """
    groups_frame = _pl.from_records(
        [
            (
                list(map(proteins.__getitem__, ks)),
                list(map(peptides.__getitem__, vs)),
            )
            for ks, vs in groups
        ],
        orient="row",
        schema=(
            ("protein_group", _pl.List),
            "peptide",
        ),
    ).explode("peptide")

    peptides_frame = _pl.from_records(
        list(zip(peptides, proteotypic)),
        orient="row",
        schema=(
            "peptide",
            ("proteotypic", _pl.Boolean),
        ),
    )

    return peptides_frame.join(groups_frame, on="peptide")


def infer_sparse_conncomp(
    matrix: _sparray,
    weights: np.ndarray = None,
    use_max_weight: bool = False,
    infer_form: _Optional[_Literal["csr", "csc"]] = None,  # noqa: F821
    parallel_kwargs: dict = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Given a matrix-encoded graph, perform inference in parallel on connected components

    For more information, see :py:func:`infer_sparse_graph`.

    Parameters
    ----------
    matrix : sparray
        sparse array encoding peptides as rows and proteins as columns
    weights : numpy.ndarray, optional
        array of peptide weights. If unspecified or ``None``, use equal weights for all peptides.
    use_max_weight : boolean
        If ``True``, protein weight will be computed as the maximum peptide weight.
        If ``False``, the sum of weights will be used, allowing for slightly faster matrix operations.
    infer_form : ("csr", "csc"), optional
        Convert each component to the named form before inference. If ``None``, no conversion is done.
        This parameter is a tuning option that should not be specified for normal uses.
    parallel_kwargs : dict, optional
        Keyword arguments passed to :py:func:`joblib.Parallel`.

    Returns
    -------
    assignment : list[tuple]
        list of ``(protein_idxs, peptide_idxs)``
    proteotypic : numpy.ndarray
        array of booleans indicating proteotypicity
    """
    n_peps, n_prots = matrix.shape

    if weights is None:
        weights = np.ones(n_peps, dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
        assert np.all(
            np.isfinite(weights) & (weights > 0)
        ), "Some weights were not positive and/or finite!"
        assert weights.shape == (
            n_peps,
        ), f"Unexpected shape for weights: {weights.shape}"

    if parallel_kwargs is None:
        csr_mat = _to_canonical(matrix, "csr")
        n_comp, row_labels, col_labels = _get_connected_components(csr_mat)

        row_order = np.argsort(row_labels, kind="stable")
        row_splits = np.zeros(n_comp + 1, dtype=np.int64)
        np.cumsum(np.bincount(row_labels, minlength=n_comp), out=row_splits[1:])

        col_order = np.argsort(col_labels, kind="stable")
        col_splits = np.zeros(n_comp + 1, dtype=np.int64)
        np.cumsum(np.bincount(col_labels, minlength=n_comp), out=col_splits[1:])

        comp_work = (row_splits[1:] - row_splits[:-1]) * (
            col_splits[1:] - col_splits[:-1]
        )
        if np.any(row_splits[1:] == row_splits[:-1]) or np.any(
            col_splits[1:] == col_splits[:-1]
        ):
            raise ValueError("Connected component had no peptides or proteins!")
        comp_order = np.argsort(-comp_work, kind="stable")

        comp_n_grps, pep_local_grp, prot_local_grp, ptyp = (
            _solve_all_components_csr(
                comp_order,
                row_order,
                row_splits,
                col_order,
                col_splits,
                csr_mat.indptr.astype(np.int64, copy=False),
                csr_mat.indices.astype(np.int64, copy=False),
                weights,
                bool(use_max_weight),
            )
        )
        n_grps, gp_splits, gp_arr, pep_splits, pep_arr = (
            _pack_component_groups(
                n_comp,
                comp_n_grps,
                row_order,
                row_splits,
                col_order,
                col_splits,
                pep_local_grp,
                prot_local_grp,
            )
        )
        result = [
            (
                gp_arr[gp_splits[g] : gp_splits[g + 1]],
                pep_arr[pep_splits[g] : pep_splits[g + 1]],
            )
            for g in range(n_grps)
        ]
        return result, ptyp

    def infer_component(comp):
        submat, peps, prots = comp

        if not len(peps):
            raise ValueError("Connected component had no peptides!")
        if not len(prots):
            raise ValueError("Connected component had no proteins!")

        # If requested, convert submatrix form
        if infer_form is not None:
            submat = _to_canonical(submat, infer_form)

        # Run inference
        res, ptyp = infer_sparse_graph(submat, weights[peps], use_max_weight)

        return prots, peps, res, ptyp

    result = []
    proteotypicity = np.zeros(n_peps, dtype=bool)

    _par_kwargs = dict(
        # defaults
        dict(
            n_jobs=-1,  # Use number of cores
            prefer="processes",  # Prefer avoiding GIL overhead, but allow overriding via context manager
        ),
        # required value
        return_as="generator_unordered",
        # overrides from user
        **(parallel_kwargs or {}),
    )

    _logger.debug(
        "User provided parameters for joblib.Parallel: %s", parallel_kwargs
    )
    _logger.debug(
        "Will use following parameters for joblib.Parallel: %s", _par_kwargs
    )

    par = Parallel(
        **_par_kwargs,
    )
    par_res_iter = par(
        map(delayed(infer_component), _iter_connected_components(matrix))
    )

    for prots, peps, res, ptyp in par_res_iter:
        # Convert the result back to outer indices
        result += [(prots[ks], peps[vs]) for ks, vs in res]
        proteotypicity[peps] = ptyp

    return result, proteotypicity


@_njit(nogil=True, parallel=True)
def _solve_all_components_csr(
    comp_order: np.ndarray,
    row_order: np.ndarray,
    row_splits: np.ndarray,
    col_order: np.ndarray,
    col_splits: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    use_max_weight: bool,
):
    n_comp = len(comp_order)
    n_peps = len(weights)
    n_prots = len(col_order)
    ptyp = np.zeros(n_peps, dtype=np.bool_)
    comp_n_grps = np.zeros(n_comp, dtype=np.int64)
    pep_local_grp = np.empty(n_peps, dtype=np.int64)
    prot_local_grp = np.full(n_prots, -1, dtype=np.int64)

    for idx_c in _prange(n_comp):
        c = comp_order[idx_c]
        rs, re_ = row_splits[c], row_splits[c + 1]
        cs, ce_ = col_splits[c], col_splits[c + 1]
        np_c = re_ - rs
        nk_c = ce_ - cs

        if nk_c == 1:
            comp_n_grps[c] = 1
            prot_local_grp[cs] = 0
            for i in range(np_c):
                r = row_order[rs + i]
                ptyp[r] = True
                pep_local_grp[rs + i] = 0
            continue

        c_slice = col_order[cs:ce_]
        uncovered = np.ones(np_c, dtype=np.bool_)
        rem = np_c
        local_g = 0
        while rem > 0:
            prot_weights = np.zeros(nk_c, dtype=np.float64)
            pep_counts = np.zeros(nk_c, dtype=np.int64)
            for i in range(np_c):
                if uncovered[i]:
                    r = row_order[rs + i]
                    w = weights[r]
                    for e in range(indptr[r], indptr[r + 1]):
                        lj = np.searchsorted(c_slice, indices[e])
                        pep_counts[lj] += 1
                        if use_max_weight:
                            if w > prot_weights[lj]:
                                prot_weights[lj] = w
                        else:
                            prot_weights[lj] += w

            opt_prot = 0
            best_w = prot_weights[0]
            for j in range(1, nk_c):
                if prot_weights[j] > best_w:
                    best_w = prot_weights[j]
                    opt_prot = j

            covered_now = np.zeros(np_c, dtype=np.bool_)
            n_cov = 0
            shared_counts = np.zeros(nk_c, dtype=np.int64)
            for i in range(np_c):
                if uncovered[i]:
                    r = row_order[rs + i]
                    has_opt = False
                    for e in range(indptr[r], indptr[r + 1]):
                        if np.searchsorted(c_slice, indices[e]) == opt_prot:
                            has_opt = True
                            break
                    if has_opt:
                        covered_now[i] = True
                        n_cov += 1
                        for e in range(indptr[r], indptr[r + 1]):
                            shared_counts[np.searchsorted(c_slice, indices[e])] += 1

            for j in range(nk_c):
                if (
                    shared_counts[j] == pep_counts[j]
                    and shared_counts[j] == n_cov
                    and shared_counts[j] > 0
                ):
                    prot_local_grp[cs + j] = local_g

            for i in range(np_c):
                if covered_now[i]:
                    uncovered[i] = False
                    pep_local_grp[rs + i] = local_g
                    rem -= 1
            local_g += 1

        comp_n_grps[c] = local_g
        for i in range(np_c):
            r = row_order[rs + i]
            g_assigned = pep_local_grp[rs + i]
            is_ptyp = True
            for e in range(indptr[r], indptr[r + 1]):
                g_p = prot_local_grp[cs + np.searchsorted(c_slice, indices[e])]
                if g_p >= 0 and g_p != g_assigned:
                    is_ptyp = False
                    break
            ptyp[r] = is_ptyp

    return comp_n_grps, pep_local_grp, prot_local_grp, ptyp


@_njit(nogil=True)
def _pack_component_groups(
    n_comp: int,
    comp_n_grps: np.ndarray,
    row_order: np.ndarray,
    row_splits: np.ndarray,
    col_order: np.ndarray,
    col_splits: np.ndarray,
    pep_local_grp: np.ndarray,
    prot_local_grp: np.ndarray,
):
    total_grps = 0
    for c in range(n_comp):
        total_grps += comp_n_grps[c]

    grp_prot_counts = np.zeros(total_grps, dtype=np.int64)
    grp_pep_counts = np.zeros(total_grps, dtype=np.int64)

    g_base = 0
    for c in range(n_comp):
        for j in range(col_splits[c], col_splits[c + 1]):
            lg = prot_local_grp[j]
            if lg >= 0:
                grp_prot_counts[g_base + lg] += 1
        for i in range(row_splits[c], row_splits[c + 1]):
            grp_pep_counts[g_base + pep_local_grp[i]] += 1
        g_base += comp_n_grps[c]

    grp_prot_splits = np.zeros(total_grps + 1, dtype=np.int64)
    grp_pep_splits = np.zeros(total_grps + 1, dtype=np.int64)
    for g in range(total_grps):
        grp_prot_splits[g + 1] = grp_prot_splits[g] + grp_prot_counts[g]
        grp_pep_splits[g + 1] = grp_pep_splits[g] + grp_pep_counts[g]

    grp_prots = np.empty(grp_prot_splits[total_grps], dtype=np.int64)
    grp_peps = np.empty(grp_pep_splits[total_grps], dtype=np.int64)
    prot_write = grp_prot_splits[:-1].copy()
    pep_write = grp_pep_splits[:-1].copy()

    g_base = 0
    for c in range(n_comp):
        for j in range(col_splits[c], col_splits[c + 1]):
            lg = prot_local_grp[j]
            if lg >= 0:
                gid = g_base + lg
                grp_prots[prot_write[gid]] = col_order[j]
                prot_write[gid] += 1
        for i in range(row_splits[c], row_splits[c + 1]):
            gid = g_base + pep_local_grp[i]
            grp_peps[pep_write[gid]] = row_order[i]
            pep_write[gid] += 1
        g_base += comp_n_grps[c]

    return total_grps, grp_prot_splits, grp_prots, grp_pep_splits, grp_peps


def infer_sparse_graph(
    mat: _Union[_csr_array, _csc_array],
    weights: np.ndarray = None,
    use_max_weight: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Perform greedy set-cover on the given sparse matrix, using the given peptide weights

    Depending on the value of ``use_max_weight`` weights for a protein will be computed as either the sum
    or maximum of peptide weights.

    This implementation employs matrix multiplication to optimize operations on the graph, providing
    a large speedup over dict- or set-based implementations. This is inspired by the ``set_cover_greedy``
    method from `geomcover <https://github.com/peekxc/geomcover/blob/master/src/geomcover/cover.py>`_,
    originally under Apache 2.0 license. However, this implementation employs additional steps to
    perform exclusive assignment of peptides to groups, grouping of ambiguous proteins, and determination
    of which peptides are "proteotypic", meaning they unambiguously identify the group. Non-proteotypic
    peptides are typically excluded from quantification of protein groups.

    Parameters
    ----------
    mat :
        sparse array encoding peptides as rows and proteins as columns
    weights :
        array of peptide weights. If unspecified or ``None``, use equal weights for all peptides.
    use_max_weight :
        If ``True``, protein weight will be computed as the maximum peptide weight.
        If ``False``, the sum of weights will be used, allowing for slightly faster matrix operations.

    Returns
    -------
    assignment : list[tuple[numpy.ndarray, numpy.ndarray]]
        list of ``(protein_idxs, peptide_idxs)``
    proteotypic : numpy.ndarray
        array of booleans indicating proteotypicity
    """
    n_peps, n_prots = mat.shape

    _logger.debug("Starting inference with graph:\n%s", mat)

    if weights is None:
        weights = np.ones(n_peps)
    else:
        assert np.all(
            np.isfinite(weights) & (weights > 0)
        ), "Some weights were not positive and/or finite!"

    assert weights.shape == (
        n_peps,
    ), f"Unexpected shape for weights: {weights.shape}"

    _logger.debug("Weights are:  %s", weights)

    assignment = []
    pep_cover = np.zeros(n_peps, dtype=bool)
    while not np.all(pep_cover):
        # Compute which peptides are still uncovered
        uncovered = 1 - pep_cover

        # Pick next protein
        if not use_max_weight:
            # Use efficient matrix multiplication to sum uncovered weight
            prot_weights = (uncovered * weights) @ mat
        else:
            # We must compute a full weight matrix, then reduce each column
            prot_weights = mat * (uncovered * weights)[:, np.newaxis]
            _logger.debug("Taking max over weight matrix: %s", prot_weights)

            prot_weights = prot_weights.max(axis=0)

        _logger.debug("New weights: %s", prot_weights)
        assert prot_weights.shape == (n_prots,)

        opt_prot = prot_weights.argmax()
        _logger.debug(
            "Best next protein %d has weight %f", opt_prot, prot_weights.max()
        )

        # Compute peptides covered by next prot.
        pep_mask = uncovered * mat[:, [opt_prot]].reshape(-1)
        _logger.debug("Best next protein coverage mask: %s", pep_mask)
        assert pep_mask.shape == (
            n_peps,
        ), f"Unexpected shape for coverage mask: {pep_mask.shape}"

        # In scipy < 1.15.0 `nonzero()` returns a 2-tuple here; later versions return a 1-tuple
        peps = pep_mask.nonzero()[-1]
        _logger.debug("Best next protein covers: %s", peps)

        # Check for subsumed proteins

        # Count uncovered peptides for each protein
        pep_counts = uncovered @ mat

        # Count uncovered peptides shared with the picked protein
        shared_counts = (pep_mask * uncovered) @ mat
        _logger.debug("Proteins have shared counts: %s", shared_counts)
        assert shared_counts.shape == (
            n_prots,
        ), f"Unexpected shape for protein shared_counts: {shared_counts.shape}"

        # We'll subsume all proteins with the same uncovered peptides as opt_prot
        subsumed = (
            (shared_counts == pep_counts)
            * (shared_counts == len(peps))
            * (shared_counts > 0)
        )
        _logger.debug("Subsume mask: %s", subsumed)
        assert subsumed.shape == (
            n_prots,
        ), f"Unexpected shape for subsume mask: {subsumed.shape}"

        # Get indices of subsumed proteins; this will include our optimal index

        # In scipy < 1.15.0 `nonzero()` returns a 2-tuple here; later versions return a 1-tuple
        subsumed_prots = subsumed.nonzero()[-1]

        _logger.debug("Will subsume proteins: %s", subsumed_prots)
        assert len(subsumed_prots) >= 1, "Not enough subsumed proteins!"
        assert (
            opt_prot in subsumed_prots
        ), "Chosen protein not in subsumed set!"

        # Record assignment of peptides
        assignment.append((subsumed_prots, peps))

        # Update coverage
        pep_cover[peps] = True
        _logger.debug("New peptide coverage: %s", pep_cover)

    _logger.debug("Got assignment:\n%s", assignment)

    proteotypic = compute_proteotypicity(mat, assignment)

    return assignment, proteotypic


def compute_proteotypicity(
    mat: _Union[_csr_array, _csc_array],
    assignment,
):
    """
    Compute proteotypicity for the given graph and grouping

    It is assumed that all peptides are assigned.

    Parameters
    ----------
    mat :
        sparse-matrix encoded graph
    assignment :
        list of ``(protein_idxs, peptide_idxs)``

    Returns
    -------
    out : numpy.ndarray
        Boolean array giving roteotypicity for each peptide
    """
    _logger = _logging.getLogger(
        ".".join([__name__, compute_proteotypicity.__name__])
    )

    n_peps, n_prots = mat.shape
    n_grps = len(assignment)

    _logger.debug(
        "Computing proteotypicity for %d peptides in %d groups (%d proteins)",
        n_peps,
        n_grps,
        n_prots,
    )

    # The concept behind this calculation is simple:
    # 1. Construct a representation of the grouping as a matrix
    # 2. Multiply this by our graph to build a matrix-encoded peptide-to-group graph
    # 3. Efficiently reduce the peptide-to-group graph to a proteotypicity mask

    # 1. Build the grouping as a matrix, with each group as a column and each protein as a row.
    # We can do this efficiently using the CSC format, as we already have arrays of protein indices for each group.

    # Build pointers for each group
    grp_indptr = np.zeros(n_grps + 1, dtype=np.uint32)
    grp_indptr[1:] = [len(ps) for ps, _ in assignment]
    grp_indptr.cumsum(out=grp_indptr)

    grp_n_edges = grp_indptr[-1]

    # Copy protein indices into the compressed array
    grp_indices = np.zeros(grp_n_edges, dtype=int)
    for (ps, _), i, j in zip(
        assignment, grp_indptr[:-1], grp_indptr[1:], strict=True
    ):
        grp_indices[i:j] = ps
        grp_indices[i:j].sort()

    # All edges have the same value
    grp_dat = np.ones(grp_n_edges, dtype=bool)

    grp_mat = _csc_array(
        (grp_dat, grp_indices, grp_indptr), shape=(n_prots, n_grps)
    )

    assert grp_mat.shape == (
        n_prots,
        n_grps,
    ), f"Unexpected shape for protein-to-group graph: {grp_mat.shape}"

    # 2. Multiply the peptide-to-protein graph by the group graph.
    # This will give a matrix with a row per peptide and a column per group.
    pep_to_grp = mat @ grp_mat

    assert pep_to_grp.shape == (
        n_peps,
        n_grps,
    ), f"Peptide-to-group graph had unexpected shape {pep_to_grp.shape} (expected {(n_peps, n_grps)})"

    # 3a. Sum the peptide-to-group matrix to get a group count per peptide.
    pep_grp_counts = pep_to_grp.sum(axis=1)
    _logger.debug("Peptides have group counts: %s", pep_grp_counts)

    assert pep_grp_counts.shape == (
        n_peps,
    ), f"Unexpected shape for peptide group counts: {pep_grp_counts.shape}"

    # Check that all peptides were assigned
    assert np.all(
        pep_grp_counts > 0
    ), "Not all peptides were assigned to at lest one group!"

    # 3b. Compute proteotypicity
    proteotypic = pep_grp_counts == 1

    _logger.debug("Got proteotypicity: %s", proteotypic)

    return proteotypic
