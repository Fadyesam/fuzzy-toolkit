"""Fuzzy relations (Section 5).

A fuzzy relation between two universes X and Y is stored as a 2-D NumPy
array R, where R[i, j] is the membership degree of the pair (X[i], Y[j]).

Functions:
    build_relation        - fuzzy Cartesian product of two fuzzy sets
    max_min               - max-min composition (loop version)
    max_min_vectorized    - max-min composition (broadcasting version)
    much_greater_relation - "y is much greater than x"
"""

import numpy as np


def build_relation(muA, muB, tnorm_func):
    """Build the relation R(a, b) = tnorm(muA(a), muB(b)).

    muA, muB   : 1-D membership vectors.
    tnorm_func : element-wise NumPy function such as np.minimum or np.multiply.
    Returns an array of shape (len(muA), len(muB)).

    Example:
        >>> build_relation([0.2, 0.7, 0.4], [0.5, 0.6], np.minimum)
        array([[0.2, 0.2],
               [0.5, 0.6],
               [0.4, 0.4]])
    """
    muA = np.asarray(muA, dtype=float)
    muB = np.asarray(muB, dtype=float)
    # muA[:, None] is a column (n, 1), muB[None, :] is a row (1, m).
    # Broadcasting pairs every element of muA with every element of muB.
    return tnorm_func(muA[:, None], muB[None, :])


def max_min(R, S):
    """Max-min composition with loops: (R o S)(x, z) = max_y min(R(x, y), S(y, z)).

    R : 2-D array of shape (n, m).  S : 2-D array of shape (m, p).
    Returns an array of shape (n, p).
    Raises ValueError if R.shape[1] != S.shape[0].

    Example:
        >>> max_min([[0.5, 0.1], [0.2, 0.9]], [[0.6, 0.4], [0.5, 0.8]])
        array([[0.5, 0.4],
               [0.5, 0.8]])
    """
    R = np.asarray(R, dtype=float)
    S = np.asarray(S, dtype=float)
    if R.shape[1] != S.shape[0]:
        raise ValueError("R.shape[1] must equal S.shape[0]")

    result = np.zeros((R.shape[0], S.shape[1]))
    for i in range(R.shape[0]):
        for j in range(S.shape[1]):
            best = 0.0
            for k in range(R.shape[1]):
                best = max(best, min(R[i, k], S[k, j]))
            result[i, j] = best
    return result


def max_min_vectorized(R, S):
    """Max-min composition with broadcasting (same result as max_min).

    Example:
        >>> max_min_vectorized([[0.5, 0.1], [0.2, 0.9]], [[0.6, 0.4], [0.5, 0.8]])
        array([[0.5, 0.4],
               [0.5, 0.8]])
    """
    R = np.asarray(R, dtype=float)
    S = np.asarray(S, dtype=float)
    if R.shape[1] != S.shape[0]:
        raise ValueError("R.shape[1] must equal S.shape[0]")

    # R[:, :, None] has shape (n, m, 1) and S[None, :, :] has shape (1, m, p).
    # np.minimum gives shape (n, m, p); the max over axis 1 (the middle
    # universe) leaves shape (n, p).
    return np.max(np.minimum(R[:, :, None], S[None, :, :]), axis=1)


def much_greater_relation(X, Y):
    """Relation "y is much greater than x": mu(x, y) = (y - x) / 4, clipped to [0, 1].

    X, Y : 1-D arrays of numbers.
    Returns an array of shape (len(X), len(Y)).

    Example:
        >>> much_greater_relation([3, 4], [3, 5, 7])
        array([[0.  , 0.5 , 1.  ],
               [0.  , 0.25, 0.75]])
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    return np.clip((Y[None, :] - X[:, None]) / 4.0, 0.0, 1.0)
