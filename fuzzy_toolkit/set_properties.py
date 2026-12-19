"""Fuzzy set properties and terminology module (Team 3)."""

import numpy as np


def support(mu, x):
    """Find all elements in the universe with a non-zero membership degree.

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.

    Returns:
        np.ndarray: Subset of x where mu > 0.
    """
    mu = np.asarray(mu, dtype=float)
    x = np.asarray(x)
    return x[mu > 0]


def core(mu, x):
    """Find all elements in the universe with full membership (mu == 1).

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.

    Returns:
        np.ndarray: Subset of x where mu is equal to 1.0.
    """
    mu = np.asarray(mu, dtype=float)
    x = np.asarray(x)
    return x[np.isclose(mu, 1.0)]


def alpha_cut(mu, x, alpha):
    """Compute the alpha-cut of a fuzzy set (mu >= alpha).

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.
        alpha (float): Cut threshold in [0, 1].

    Returns:
        np.ndarray: Crisp subset of x meeting the threshold.
    """
    mu = np.asarray(mu, dtype=float)
    x = np.asarray(x)
    return x[mu >= alpha]


def strong_alpha_cut(mu, x, alpha):
    """Compute the strong alpha-cut of a fuzzy set (mu > alpha).

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.
        alpha (float): Cut threshold in [0, 1].

    Returns:
        np.ndarray: Crisp subset of x strictly above the threshold.
    """
    mu = np.asarray(mu, dtype=float)
    x = np.asarray(x)
    return x[mu > alpha]


def cardinality(mu):
    """Calculate the scalar cardinality (sum of all membership degrees).

    Args:
        mu (np.ndarray): Membership values.

    Returns:
        float: Sum of membership degrees.
    """
    mu = np.asarray(mu, dtype=float)
    return float(np.sum(mu))


def relative_cardinality(mu):
    """Calculate the relative cardinality (average membership degree).

    Args:
        mu (np.ndarray): Membership values.

    Returns:
        float: Cardinality divided by the number of elements (0.0 if empty).
    """
    mu = np.asarray(mu, dtype=float)
    if mu.size == 0:
        return 0.0
    return float(np.sum(mu) / mu.size)


def is_convex(mu):
    """Check if the discrete fuzzy set is convex (single-peaked).

    Args:
        mu (np.ndarray): Membership values ordered along the universe.

    Returns:
        bool: True if values rise to a peak then fall without rising again.
    """
    mu = np.asarray(mu, dtype=float)
    if mu.size <= 1:
        return True
    peak = int(np.argmax(mu))
    increasing = np.all(np.diff(mu[: peak + 1]) >= -1e-12)
    decreasing = np.all(np.diff(mu[peak:]) <= 1e-12)
    return bool(increasing and decreasing)


def is_symmetric(mu, x=None):
    """Check if the fuzzy set is symmetric around its center.

    Args:
        mu (np.ndarray): Membership values.
        x (np.ndarray, optional): Universe values. If omitted, symmetry is
            checked by comparing mu with its reversed array.

    Returns:
        bool: True if the fuzzy set is symmetric, False otherwise.
    """
    mu = np.asarray(mu, dtype=float)
    if mu.size <= 1:
        return True

    if x is None:
        return bool(np.allclose(mu, mu[::-1]))

    x = np.asarray(x, dtype=float)
    center = x[int(np.argmax(mu))]
    for i, value in enumerate(x):
        reflected = 2 * center - value
        matches = np.where(np.isclose(x, reflected))[0]
        if len(matches) and not np.isclose(mu[i], mu[matches[0]]):
            return False
    return True


def bandwidth(mu, x):
    """Calculate the discrete bandwidth as max(support) - min(support).

    Args:
        mu (np.ndarray): Membership values.
        x (np.ndarray): Universe of discourse values.

    Returns:
        float: Width of the discrete support, or 0.0 if support is empty.
    """
    pts = support(mu, x)
    if pts.size == 0:
        return 0.0
    return float(pts.max() - pts.min())
