"""Fuzzy relations (Section 5).

A fuzzy relation between two universes X and Y is stored as a 2-D NumPy
array R, where R[i, j] is the membership degree of the pair (X[i], Y[j]).

Functions:
    build_relation        - fuzzy Cartesian product of two fuzzy sets
    max_min               - max-min composition (loop version)
    max_min_vectorized    - max-min composition (broadcasting version)
    much_greater_relation - "y is much greater than x"

Every function checks its inputs and raises ValueError when they are wrong
(wrong number of dimensions, empty, NaN/inf, membership outside [0, 1],
or matrices that cannot be composed).
"""

import numpy as np


def _to_array(x, ndim, name, membership=False):
    """Private helper: convert x to a float array and validate it.

    Checks the number of dimensions, that x is not empty, that it has no
    NaN/inf, and (if membership=True) that every value is in [0, 1].
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got {x.ndim}-D")
    if x.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must not contain NaN or inf")
    if membership and (x.min() < 0 or x.max() > 1):
        raise ValueError(f"{name} values must be between 0 and 1")
    return x


def build_relation(muA, muB, tnorm_func):
    """Build the relation R(a, b) = tnorm(muA(a), muB(b)).

    muA, muB   : 1-D membership vectors (values in [0, 1]).
    tnorm_func : element-wise NumPy function such as np.minimum or np.multiply.
    Returns an array of shape (len(muA), len(muB)).
    Raises ValueError for invalid vectors and TypeError if tnorm_func
    is not callable.

    Example:
        >>> build_relation([0.2, 0.7, 0.4], [0.5, 0.6], np.minimum)
        array([[0.2, 0.2],
               [0.5, 0.6],
               [0.4, 0.4]])
    """
    muA = _to_array(muA, 1, "muA", membership=True)
    muB = _to_array(muB, 1, "muB", membership=True)
    if not callable(tnorm_func):
        raise TypeError("tnorm_func must be a function such as np.minimum")
    # muA[:, None] is a column (n, 1), muB[None, :] is a row (1, m).
    # Broadcasting pairs every element of muA with every element of muB.
    return tnorm_func(muA[:, None], muB[None, :])


def max_min(R, S):
    """Max-min composition with loops: (R o S)(x, z) = max_y min(R(x, y), S(y, z)).

    R : 2-D array of shape (n, m).  S : 2-D array of shape (m, p).
    Values must be in [0, 1].
    Returns an array of shape (n, p).
    Raises ValueError if R or S is not 2-D / is invalid, or if
    R.shape[1] != S.shape[0].

    Example:
        >>> max_min([[0.5, 0.1], [0.2, 0.9]], [[0.6, 0.4], [0.5, 0.8]])
        array([[0.5, 0.4],
               [0.5, 0.8]])
    """
    R = _to_array(R, 2, "R", membership=True)
    S = _to_array(S, 2, "S", membership=True)
    if R.shape[1] != S.shape[0]:
        raise ValueError(
            f"cannot compose R {R.shape} with S {S.shape}: "
            "R.shape[1] must equal S.shape[0]"
        )

    result = np.zeros((R.shape[0], S.shape[1]))
    for i in range(R.shape[0]):
        for j in range(S.shape[1]):
            best = 0.0
            for k in range(R.shape[1]):
                best = max(best, min(R[i, k], S[k, j]))
            result[i, j] = best
    return result


def max_min_vectorized(R, S):
    """Max-min composition with broadcasting (same result and checks as max_min).

    Example:
        >>> max_min_vectorized([[0.5, 0.1], [0.2, 0.9]], [[0.6, 0.4], [0.5, 0.8]])
        array([[0.5, 0.4],
               [0.5, 0.8]])
    """
    R = _to_array(R, 2, "R", membership=True)
    S = _to_array(S, 2, "S", membership=True)
    if R.shape[1] != S.shape[0]:
        raise ValueError(
            f"cannot compose R {R.shape} with S {S.shape}: "
            "R.shape[1] must equal S.shape[0]"
        )

    # R[:, :, None] has shape (n, m, 1) and S[None, :, :] has shape (1, m, p).
    # np.minimum gives shape (n, m, p); the max over axis 1 (the middle
    # universe) leaves shape (n, p).
    return np.max(np.minimum(R[:, :, None], S[None, :, :]), axis=1)


def much_greater_relation(X, Y):
    """Relation "y is much greater than x": mu(x, y) = (y - x) / 4, clipped to [0, 1].

    X, Y : 1-D arrays of numbers (any real values, no NaN/inf).
    Returns an array of shape (len(X), len(Y)).
    Raises ValueError if X or Y is not a valid 1-D array.

    Example:
        >>> much_greater_relation([3, 4], [3, 5, 7])
        array([[0.  , 0.5 , 1.  ],
               [0.  , 0.25, 0.75]])
    """
    X = _to_array(X, 1, "X")
    Y = _to_array(Y, 1, "Y")
    return np.clip((Y[None, :] - X[:, None]) / 4.0, 0.0, 1.0)
