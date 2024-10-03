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
    iter_connected_components as _iter_connected_components,
    to_canonical as _to_canonical,
)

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
) -> _pl.DataFrame:
    """
    Given a table of peptides, perform inference and return a Polars DataFrame of protein groups.

    Parameters
    ----------
    peptides_table: A table with a single row per peptide
    peptide_column: A column name or `Expr` whose value is a unique identifier for each peptide
    protein_column: A column name or `Expr` whose value is the set of protein identifiers associated with each peptide
    heuristic: The name of a built-in heuristic (one of "len", "nsp", "errprob", "qvalue"), or None. Ignored if
               `weight_column` is specified. When neither `heuristic` nor `weight_column` is specified (or if both
               ore None) the default "len" will be used.
    errprob_column: A column name or `Expr` whose value is peptide posterior error probability (PEP). Required when
                    heuristic is one of "nsp" or "errprob".
    qvalue_column: A column name or `Expr` whose value is peptide q-value. Required when heuristic is "qvalue".
    weight_column: A column name or `Expr` giving peptide weights. All values must be finite and positive.
    use_max_weight: True if weights should be summed to give protein weights, or False to use the sum. Ignored unless
                    `weight_column` is specified.

    Returns
    -------
    A Polars DataFrame, with the following columns:
        - `peptide`: Column containing peptide identifiers
        - `protein_group`: Column containing lists of protein identifiers, specifying each peptide's group
        - `proteotypic`: Column with boolean proteotypicity for each peptide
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

    if weights_expr is not None:
        if not isinstance(peptide_column, _pl.Expr):
            peptide_column = _pl.col(peptide_column)

        _data = peptides_table.with_columns(
            __peptide=_pl.struct(
                peptide_column.alias("__sequence"),
                weights_expr.alias("__weight"),
            )
        )
        peptide_column = "__peptide"
    else:
        _data = peptides_table

    # Convert the graph to a matrix
    mat, peps, prots = _build_sparse_graph(
        _data,
        peptide_column=peptide_column,
        protein_column=protein_column,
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
    )

    return peptides_group_frame(
        res,
        prots,
        peps,
        ptyp,
    )


def get_heuristic(
    heuristic: _Literal[
        None, "len", "nsp", "errprob", "qvalue"  # noqa: F821
    ] = None,
    errprob_column: _Union[None, str, _pl.Expr] = None,
    qvalue_column: _Union[None, str, _pl.Expr] = None,
) -> _Tuple[_Optional[_pl.Expr], bool]:
    """
    Given a heuristic name or column of weights, return an appropriate expression and reduction strategy (max or sum).

    Parameters
    ----------
    heuristic: The name of a built-in heuristic (one of "len", "nsp", "errprob", "qvalue"), or None. When unspecified
               (or None) the default "len" will be used.
    errprob_column: A column name or `Expr` whose value is peptide posterior error probability (PEP). Required when
                    heuristic is one of "nsp" or "errprob", otherwise ignored.
    qvalue_column: A column name or `Expr` whose value is peptide q-value. Required when heuristic is "qvalue",
                   otherwise ignored.

    Returns
    -------
    weight_expr: polars.Expr giving weights for each peptide row, or `None` to use equal weights
    use_max_weight: True if weights should be summed to give protein weights, or False to use the sum.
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
    Convert an index-based grouping result into a Polars DataFrame with a row per peptide.

    Parameters
    ----------
    groups: List of (protein_idxs, peptide_idxs) tuples
    proteins: List of protein identifiers, corresponding to indices in `groups`
    peptides: List of peptide identifiers, corresponding to indices in `groups`
    proteotypic: Array of peptide proteotypicity flags

    Returns
    -------
    A Polars DataFrame, with the following columns:
        - `peptide`: Column containing peptide identifiers
        - `protein_group`: Column containing lists of protein identifiers, specifying each peptide's group
        - `proteotypic`: Column with boolean proteotypicity for each peptide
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
    Given a matrix-encoded graph, perform inference in parallel on connected components. For more information, see
    `infer_sparse_graph`.

    Parameters
    ----------
    matrix: sparse array encoding peptides as rows and proteins as columns
    weights: array of peptide weights. If unspecified or `None`, use equal weights for all peptides.
    use_max_weight: If True, protein weight will be computed as the maximum peptide weight. If False,
                    the sum of weights will be used, allowing for slightly faster matrix operations.
    infer_form: Convert each component to the named form before inference. If None, no conversion is done.
                This parameter is a tuning option that should not be specified for normal uses.

    Returns
    -------
    assignment: list of (protein_idxs, peptide_idxs)
    proteotypic: array of booleans indicating proteotypicity
    """
    n_peps, n_prots = matrix.shape

    if weights is None:
        weights = np.ones(n_peps)

    def infer_component(comp):
        submat, peps, prots = comp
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


def infer_sparse_graph(
    mat: _Union[_csr_array, _csc_array],
    weights: np.ndarray = None,
    use_max_weight: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    Perform greedy set-cover on the given sparse matrix, using the given peptide weights. Depending on the value
    of `use_max_weight` weights for a protein will be computed as either the sum or maximum of peptide weights.

    This implementation employs matrix multiplication to optimize operations on the graph, providing
    a large speedup over dict- or set-based implementations. This is inspired by the `set_cover_greedy`
    method from [`geomcover`](https://github.com/peekxc/geomcover/blob/master/src/geomcover/cover.py),
    originally under Apache 2.0 license. However, this implementation employs additional steps to
    perform exclusive assignment of peptides to groups, grouping of ambiguous proteins, and determination
    of which peptides are "proteotypic", meaning they unambiguously identify the group. Non-proteotypic
    peptides are typically excluded from quantification of protein groups.

    Parameters
    ----------
    mat: sparse array encoding peptides as rows and proteins as columns
    weights: array of peptide weights. If unspecified or `None`, use equal weights for all peptides.
    use_max_weight: If True, protein weight will be computed as the maximum peptide weight. If False,
                    the sum of weights will be used, allowing for slightly faster matrix operations.

    Returns
    -------
    assignment: list of (protein_idxs, peptide_idxs)
    proteotypic: array of booleans indicating proteotypicity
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

    pep_totals = mat.sum(axis=1)
    _logger.debug("Peptides have total protein counts: %s", pep_totals)
    assert pep_totals.shape == (
        n_peps,
    ), f"Unexpected shape for peptide total protein counts: {pep_totals.shape}"
    assert np.all(
        pep_totals <= n_prots
    ), f"Computed invalid protein counts for some peptides!"

    _logger.debug("Starting inference with graph:\n%s", mat)

    assignment = []
    proteotypic = np.ones(n_peps, dtype=bool)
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

        peps = pep_mask.nonzero()[1]
        _logger.debug("Best next protein covers: %s", peps)

        # Check for subsumed proteins

        # Count uncovered peptides shared with the picked protein
        shared_counts = (pep_mask * uncovered) @ mat
        _logger.debug("Proteins have shared counts: %s", shared_counts)
        assert shared_counts.shape == (
            n_prots,
        ), f"Unexpected shape for protein shared_counts: {shared_counts.shape}"

        # We'll subsume all proteins with the same uncovered peptides as opt_prot
        subsumed = (shared_counts == len(peps)) * (shared_counts > 0)
        _logger.debug("Subsume mask: %s", subsumed)
        assert subsumed.shape == (
            n_prots,
        ), f"Unexpected shape for subsume mask: {subsumed.shape}"

        # Get indices of subsumed proteins; this will include our optimal index
        subsumed_prots = subsumed.nonzero()[1]
        _logger.debug("Will subsume proteins: %s", subsumed_prots)
        assert len(subsumed_prots) >= 1, "Not enough subsumed proteins!"
        assert (
            opt_prot in subsumed_prots
        ), "Chosen protein not in subsumed set!"

        # Record assignment of peptides
        assignment.append((subsumed_prots, peps))

        # Compute peptides that are shared outside this group

        # For each peptide, count the number of connections to this group
        pep_shared_counts = subsumed @ mat[peps, :].T
        _logger.debug("Peptides have shared counts: %s", pep_shared_counts)
        assert pep_shared_counts.shape == (
            len(peps),
        ), f"Unexpected shape for peptide shared counts: {pep_shared_counts.shape}"

        pep_shared_mask = (pep_shared_counts < pep_totals[peps]) * (
            pep_shared_counts > 0
        )
        _logger.debug("Peptides sharing mask: %s", pep_shared_mask)
        assert pep_shared_mask.shape == (
            len(peps),
        ), f"Unexpected shape for peptide sharing mask: {pep_shared_mask.shape}"

        # Update proteotypicity
        shared_peps = peps[pep_shared_mask.nonzero()[1]]
        _logger.debug("Will mark peptides as non-proteotypic: %s", shared_peps)

        proteotypic[shared_peps] = False

        # Update coverage
        pep_cover[peps] = True
        _logger.debug("New coverage: %s", pep_cover)

    _logger.debug("Got assignment:\n%s", assignment)

    return assignment, proteotypic
