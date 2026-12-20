"""Logic operators and relation utilities (Team 2).

Part of the ``fuzzy_toolkit`` package. All membership values / matrices
are handled as ``numpy.ndarray``.
"""

import numpy as np


def _validate_crisp(value, name="input"):
    """Check that ``value`` is crisp: only 0, 1, True or False.

    Parameters
    ----------
    value : scalar, list or numpy.ndarray
        The value(s) to validate.
    name : str
        Argument name, used in the error message.

    Returns
    -------
    numpy.ndarray
        The validated value as an array.

    Raises
    ------
    ValueError
        If any element is not 0, 1 or a Boolean (e.g. 0.5, 2, "a", NaN).
    """
    arr = np.asarray(value)
    if arr.dtype == bool:
        return arr
    if arr.dtype.kind in "iuf" and np.all(np.isin(arr, (0, 1))):
        return arr
    raise ValueError(
        f"{name} must contain only 0, 1 or Boolean values, got: {value!r}"
    )


def crisp_and(p, q):
    """Classical AND of two crisp (0/1) values or arrays.

    Parameters
    ----------
    p, q : int, bool or numpy.ndarray
        Crisp truth values (0/1). Arrays must be broadcastable.

    Returns
    -------
    numpy.ndarray
        Element-wise ``p AND q`` as integers (0/1).

    Raises
    ------
    ValueError
        If ``p`` or ``q`` contains anything other than 0, 1 or Boolean.
    """
    p, q = _validate_crisp(p, "p"), _validate_crisp(q, "q")
    return np.asarray(np.logical_and(p, q), dtype=int)


def crisp_or(p, q):
    """Classical OR of two crisp (0/1) values or arrays.

    Parameters
    ----------
    p, q : int, bool or numpy.ndarray
        Crisp truth values (0/1). Arrays must be broadcastable.

    Returns
    -------
    numpy.ndarray
        Element-wise ``p OR q`` as integers (0/1).

    Raises
    ------
    ValueError
        If ``p`` or ``q`` contains anything other than 0, 1 or Boolean.
    """
    p, q = _validate_crisp(p, "p"), _validate_crisp(q, "q")
    return np.asarray(np.logical_or(p, q), dtype=int)


def crisp_not(p):
    """Classical NOT of a crisp (0/1) value or array.

    Parameters
    ----------
    p : int, bool or numpy.ndarray
        Crisp truth values (0/1).

    Returns
    -------
    numpy.ndarray
        Element-wise ``NOT p`` as integers (0/1).

    Raises
    ------
    ValueError
        If ``p`` contains anything other than 0, 1 or Boolean.
    """
    p = _validate_crisp(p, "p")
    return np.asarray(np.logical_not(p), dtype=int)


def relation_matrix(X, Y, relation_func):
    """Build a relation matrix R where ``R[i, j] = relation_func(X[i], Y[j])``.

    Parameters
    ----------
    X : numpy.ndarray
        1-D array of elements of the first universe (rows).
    Y : numpy.ndarray
        1-D array of elements of the second universe (columns).
    relation_func : callable
        Function ``f(x, y)`` returning the relation value (0/1 or a
        membership degree in [0, 1]).

    Returns
    -------
    numpy.ndarray
        Matrix of shape ``(len(X), len(Y))``.
    """
    X, Y = np.asarray(X), np.asarray(Y)
    return np.array(
        [[relation_func(x, y) for y in Y] for x in X], dtype=float
    )


def max_min_composition(R, S):
    """Max-min composition of two relations: ``T = R o S``.

    ``T[i, k] = max_j min(R[i, j], S[j, k])``

    Parameters
    ----------
    R : numpy.ndarray
        Relation matrix of shape ``(m, n)``.
    S : numpy.ndarray
        Relation matrix of shape ``(n, p)``.

    Returns
    -------
    numpy.ndarray
        Composed relation of shape ``(m, p)``.

    Raises
    ------
    ValueError
        If the inner dimensions of ``R`` and ``S`` do not match.
    """
    R, S = np.asarray(R, dtype=float), np.asarray(S, dtype=float)
    if R.ndim != 2 or S.ndim != 2 or R.shape[1] != S.shape[0]:
        raise ValueError(
            f"Incompatible shapes for composition: {R.shape} and {S.shape}"
        )
    # (m, n, 1) vs (1, n, p) -> min over matching j, then max over j
    return np.max(np.minimum(R[:, :, None], S[None, :, :]), axis=1)
