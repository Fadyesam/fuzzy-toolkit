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
#------------------------------------------------------------------------------------------------------------------------------
__all__ = [
    "fuzzy_not", "fuzzy_and", "fuzzy_or",
    "fuzzy_implication", "fuzzy_equality",
    "mamdani", "larsen", "bounded_product",
    "drastic_product", "zadeh_arithmetic",
    "zadeh_maxmin", "boolean_fuzzy", "goguen",
    "rule_relation", "gmp", "gmt",
]


def _to_arr(x):
    return np.asarray(x, dtype=np.float64)


def _to_pair(a, b):
    arr_a = _to_arr(a)
    arr_b = _to_arr(b)
    try:
        np.broadcast_shapes(arr_a.shape, arr_b.shape)
    except ValueError as exc:
        raise ValueError(f"shape mismatch: {arr_a.shape} vs {arr_b.shape}") from exc
    return arr_a, arr_b


# --- Fuzzy connectives ---

def fuzzy_not(p):
    """Fuzzy negation: 1 - p."""
    return np.asarray(1.0 - _to_arr(p), dtype=np.float64)


def fuzzy_and(p, q):
    """Fuzzy conjunction: min(p, q)."""
    a, b = _to_pair(p, q)
    return np.asarray(np.minimum(a, b), dtype=np.float64)


def fuzzy_or(p, q):
    """Fuzzy disjunction: max(p, q)."""
    a, b = _to_pair(p, q)
    return np.asarray(np.maximum(a, b), dtype=np.float64)


def fuzzy_implication(p, q):
    """Fuzzy implication: max(1 - p, q)."""
    a, b = _to_pair(p, q)
    return np.asarray(np.maximum(1.0 - a, b), dtype=np.float64)


def fuzzy_equality(p, q):
    """Fuzzy equality: 1 - abs(p - q)."""
    a, b = _to_pair(p, q)
    return np.asarray(1.0 - np.abs(a - b), dtype=np.float64)


# --- T-norms ---

def mamdani(a, b):
    """Mamdani T-norm: min(a, b)."""
    x, y = _to_pair(a, b)
    return np.asarray(np.minimum(x, y), dtype=np.float64)


def larsen(a, b):
    """Larsen T-norm: a * b."""
    x, y = _to_pair(a, b)
    return np.asarray(x * y, dtype=np.float64)


def bounded_product(a, b):
    """Bounded product T-norm: max(0, a + b - 1)."""
    x, y = _to_pair(a, b)
    return np.asarray(np.maximum(0.0, x + y - 1.0), dtype=np.float64)


def drastic_product(a, b):
    """Drastic product T-norm: a if b == 1, b if a == 1, else 0."""
    x, y = _to_pair(a, b)
    out = np.where(y == 1.0, x, np.where(x == 1.0, y, 0.0))
    return np.asarray(out, dtype=np.float64)
