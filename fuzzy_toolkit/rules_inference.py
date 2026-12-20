import numpy as np

__all__ = [
    "fuzzy_not", "fuzzy_and", "fuzzy_or", "fuzzy_implication", "fuzzy_equality",
    "mamdani", "larsen", "bounded_product", "drastic_product",
    "zadeh_arithmetic", "zadeh_maxmin", "boolean_fuzzy", "goguen",
    "rule_relation", "gmp", "gmt",
]


def _to_arr(x):
    """Accept non-empty, finite real membership values from 0 to 1."""
    x = np.asarray(x)

    if x.dtype.kind not in "biuf":
        raise ValueError("Expected numeric membership values.")

    if x.size == 0:
        raise ValueError("Membership values cannot be empty.")

    if not np.all((x >= 0) & (x <= 1)):
        raise ValueError("Membership values must be between 0 and 1.")

    return x.astype(float)


def _to_pair(a, b):
    """Validate both inputs and reject incompatible shapes."""
    return np.broadcast_arrays(_to_arr(a), _to_arr(b))


def zadeh_arithmetic(a, b):
    """Return the arithmetic implication: min(1, 1 - a + b)."""
    a, b = _to_pair(a, b)
    return np.asarray(np.minimum(1.0, 1.0 - a + b))


def zadeh_maxmin(a, b):
    """Return the max-min implication: max(1 - a, min(a, b))."""
    a, b = _to_pair(a, b)
    return np.asarray(np.maximum(1.0 - a, np.minimum(a, b)))


def boolean_fuzzy(a, b):
    """Return the Boolean fuzzy implication: max(1 - a, b)."""
    a, b = _to_pair(a, b)
    return np.asarray(np.maximum(1.0 - a, b))


def goguen(a, b):
    """Return 1 if a <= b, otherwise b/a, avoiding division by zero."""
    a, b = _to_pair(a, b)
    result = np.ones(a.shape, dtype=float)
    np.divide(b, a, out=result, where=(a > b))
    return result


def rule_relation(muA, muB, func):
    """Build a rule matrix using a binary rule model."""
    muA = _to_arr(muA)
    muB = _to_arr(muB)

    if muA.ndim != 1 or muB.ndim != 1:
        raise ValueError("muA and muB must be non-empty membership vectors.")

    if not callable(func):
        raise TypeError("func must be a binary rule function.")

    result = _to_arr(func(muA[:, None], muB[None, :]))

    if result.shape != (muA.size, muB.size):
        raise ValueError("The rule function must return the full rule matrix.")

    return result

def gmp(muA_prime, R):
    """Generalized Modus Ponens using max-min composition."""
    muA_prime = _to_arr(muA_prime)
    R = _to_arr(R)

    if R.ndim != 2 or muA_prime.ndim != 1 or muA_prime.size != R.shape[0]:
        raise ValueError("A' must match the number of rows in R.")

    matches = np.minimum(muA_prime[:, None], R)
    return np.max(matches, axis=0)


def gmt(muB_prime, R):
    """Generalized Modus Tollens using max-min composition."""
    muB_prime = _to_arr(muB_prime)
    R = _to_arr(R)

    if R.ndim != 2 or muB_prime.ndim != 1 or muB_prime.size != R.shape[1]:
        raise ValueError("B' must match the number of columns in R.")

    matches = np.minimum(muB_prime, R)
    return np.max(matches, axis=1)


def fuzzy_not(p):
    """Fuzzy negation: 1 - p."""
    return np.asarray(1.0 - _to_arr(p))


def fuzzy_and(p, q):
    """Fuzzy conjunction: min(p, q)."""
    a, b = _to_pair(p, q)
    return np.asarray(np.minimum(a, b))


def fuzzy_or(p, q):
    """Fuzzy disjunction: max(p, q)."""
    a, b = _to_pair(p, q)
    return np.asarray(np.maximum(a, b))


def fuzzy_implication(p, q):
    """Fuzzy implication: max(1 - p, q)."""
    return boolean_fuzzy(p, q)


def fuzzy_equality(p, q):
    """Fuzzy equality: 1 - abs(p - q)."""
    a, b = _to_pair(p, q)
    return np.asarray(1.0 - np.abs(a - b))


def mamdani(a, b):
    """Mamdani T-norm: min(a, b)."""
    return fuzzy_and(a, b)


def larsen(a, b):
    """Larsen T-norm: a * b."""
    x, y = _to_pair(a, b)
    return np.asarray(x * y)


def bounded_product(a, b):
    """Bounded product T-norm: max(0, a + b - 1)."""
    x, y = _to_pair(a, b)
    return np.asarray(np.maximum(0.0, x + y - 1.0))


def drastic_product(a, b):
    """Drastic product T-norm: a if b == 1, b if a == 1, else 0."""
    x, y = _to_pair(a, b)
    return np.where(np.maximum(x, y) == 1, np.minimum(x, y), 0.0)
