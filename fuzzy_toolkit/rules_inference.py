import numpy as np


def zadeh_arithmetic(a, b):
    """Return the arithmetic implication: min(1, 1 - a + b)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.asarray(np.minimum(1.0, 1.0 - a + b))


def zadeh_maxmin(a, b):
    """Return the max-min implication: max(1 - a, min(a, b))."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.asarray(np.maximum(1.0 - a, np.minimum(a, b)))


def boolean_fuzzy(a, b):
    """Return the Boolean fuzzy implication: max(1 - a, b)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.asarray(np.maximum(1.0 - a, b))


def goguen(a, b):
    """Return 1 if a <= b, otherwise b/a, avoiding division by zero."""
    a, b = np.broadcast_arrays(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    )
    result = np.ones(a.shape, dtype=float)
    np.divide(b, a, out=result, where=(a > b))
    return result


def rule_relation(muA, muB, func):
    """Build an (len(muA), len(muB)) rule matrix using a binary rule model."""
    muA = np.asarray(muA, dtype=float)
    muB = np.asarray(muB, dtype=float)
    if muA.ndim != 1 or muB.ndim != 1 or not muA.size or not muB.size:
        raise ValueError("muA and muB must be non-empty membership vectors.")
    result = np.asarray(func(muA[:, None], muB[None, :]), dtype=float)
    if result.shape != (muA.size, muB.size):
        raise ValueError("The rule function must return the full rule matrix.")
    return result


def gmp(muA_prime, R):
    """Generalized Modus Ponens: infer B' from A' using max-min composition."""
    muA_prime = np.asarray(muA_prime, dtype=float)
    R = np.asarray(R, dtype=float)
    if (muA_prime.ndim != 1 or R.ndim != 2 or not R.size
            or muA_prime.size != R.shape[0]):
        raise ValueError("A' must match the number of rows in R.")
    return np.max(np.minimum(muA_prime[:, None], R), axis=0)


def gmt(muB_prime, R):
    """Generalized Modus Tollens: infer A' from B' using max-min composition."""
    muB_prime = np.asarray(muB_prime, dtype=float)
    R = np.asarray(R, dtype=float)
    if (muB_prime.ndim != 1 or R.ndim != 2 or not R.size
            or muB_prime.size != R.shape[1]):
        raise ValueError("B' must match the number of columns in R.")
    return np.max(np.minimum(muB_prime[None, :], R), axis=1)
