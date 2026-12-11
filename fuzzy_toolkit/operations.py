import numpy as np


def _validate_membership(mu):
    """Convert membership values to a NumPy array and validate them."""
    mu = np.asarray(mu, dtype=float)

    if np.any((mu < 0) | (mu > 1)):
        raise ValueError("Membership values must be between 0 and 1.")

    return mu


def _validate_two_sets(mu1, mu2):
    """Validate two membership arrays and ensure matching shapes."""
    mu1 = _validate_membership(mu1)
    mu2 = _validate_membership(mu2)

    if mu1.shape != mu2.shape:
        raise ValueError("Both membership arrays must have the same shape.")

    return mu1, mu2


def fuzzy_complement(mu):
    """Calculate the complement of a fuzzy set."""
    mu = _validate_membership(mu)
    return 1 - mu


def fuzzy_union_max(mu1, mu2):
    """Calculate fuzzy union using the maximum operator."""
    mu1, mu2 = _validate_two_sets(mu1, mu2)
    return np.maximum(mu1, mu2)


def fuzzy_intersection_min(mu1, mu2):
    """Calculate fuzzy intersection using the minimum operator."""
    mu1, mu2 = _validate_two_sets(mu1, mu2)
    return np.minimum(mu1, mu2)


def fuzzy_algebraic_product(mu1, mu2):
    """Calculate the algebraic product of two fuzzy sets."""
    mu1, mu2 = _validate_two_sets(mu1, mu2)
    return mu1 * mu2


def fuzzy_algebraic_sum(mu1, mu2):
    """Calculate the algebraic sum of two fuzzy sets."""
    mu1, mu2 = _validate_two_sets(mu1, mu2)
    return mu1 + mu2 - (mu1 * mu2)


def fuzzy_bounded_sum(mu1, mu2):
    """Calculate the bounded sum of two fuzzy sets."""
    mu1, mu2 = _validate_two_sets(mu1, mu2)
    return np.minimum(1, mu1 + mu2)


def fuzzy_bounded_difference(mu1, mu2):
    """Calculate the bounded difference of two fuzzy sets."""
    mu1, mu2 = _validate_two_sets(mu1, mu2)
    return np.maximum(0, mu1 - mu2)