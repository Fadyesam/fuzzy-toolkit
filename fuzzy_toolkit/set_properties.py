"""Fuzzy set properties and terminology module (Team 3)."""

import numpy as np


def _validate_mu(mu):
    """Validate that mu is a 1D numpy array of finite values in [0, 1]."""
    arr = np.asarray(mu, dtype=float)
    if arr.ndim != 1:
        raise ValueError("mu must be a 1D array.")
    if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError("Membership values must be finite and in [0, 1].")
    return arr


def _validate_mu_x(mu, x):
    """Validate mu and universe x have matching 1D shapes and finite values."""
    mu_arr = _validate_mu(mu)
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1:
        raise ValueError("x must be a 1D array.")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Universe values x must be finite.")
    if mu_arr.shape != x_arr.shape:
        raise ValueError("mu and x must have the same shape.")
    return mu_arr, x_arr


def _validate_alpha(alpha):
    """Validate that alpha is a finite scalar in [0, 1]."""
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not (0.0 <= float(alpha) <= 1.0):
        raise ValueError("alpha must be a finite scalar in [0, 1].")
    return float(alpha)


def support(mu, x):
    """Find all elements in the universe with a non-zero membership degree.

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.

    Returns:
        np.ndarray: Subset of x where mu > 0.
    """
    mu_arr, x_arr = _validate_mu_x(mu, x)
    return x_arr[mu_arr > 0.0]


def core(mu, x):
    """Find all elements in the universe with full membership (mu == 1).

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.

    Returns:
        np.ndarray: Subset of x where mu is equal to 1.0.
    """
    mu_arr, x_arr = _validate_mu_x(mu, x)
    return x_arr[np.isclose(mu_arr, 1.0)]


def alpha_cut(mu, x, alpha):
    """Compute the alpha-cut of a fuzzy set (mu >= alpha).

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.
        alpha (float): Cut threshold in [0, 1].

    Returns:
        np.ndarray: Crisp subset of x meeting the threshold.
    """
    mu_arr, x_arr = _validate_mu_x(mu, x)
    alpha_val = _validate_alpha(alpha)
    return x_arr[mu_arr >= alpha_val]


def strong_alpha_cut(mu, x, alpha):
    """Compute the strong alpha-cut of a fuzzy set (mu > alpha).

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.
        alpha (float): Cut threshold in [0, 1].

    Returns:
        np.ndarray: Crisp subset of x strictly above the threshold.
    """
    mu_arr, x_arr = _validate_mu_x(mu, x)
    alpha_val = _validate_alpha(alpha)
    return x_arr[mu_arr > alpha_val]


def cardinality(mu):
    """Calculate the scalar cardinality (sum of all membership degrees).

    Args:
        mu (np.ndarray): Membership values in [0, 1].

    Returns:
        float: Sum of membership degrees.
    """
    mu_arr = _validate_mu(mu)
    return float(np.sum(mu_arr))


def relative_cardinality(mu):
    """Calculate the relative cardinality (average membership degree).

    Args:
        mu (np.ndarray): Membership values in [0, 1].

    Returns:
        float: Cardinality divided by the number of elements (0.0 if empty).
    """
    mu_arr = _validate_mu(mu)
    if mu_arr.size == 0:
        return 0.0
    return float(np.sum(mu_arr) / mu_arr.size)


def is_convex(mu):
    """Check if the discrete fuzzy set is convex (single-peaked / unimodal).

    Args:
        mu (np.ndarray): Membership values ordered along the universe.

    Returns:
        bool: True if values rise to a peak (or plateau) then fall without rising again.
    """
    mu_arr = _validate_mu(mu)
    if mu_arr.size <= 1:
        return True
    peak = int(np.argmax(mu_arr))
    increasing = np.all(np.diff(mu_arr[: peak + 1]) >= -1e-12)
    decreasing = np.all(np.diff(mu_arr[peak:]) <= 1e-12)
    return bool(increasing and decreasing)


def is_symmetric(mu, x=None):
    """Check if the fuzzy set is symmetric around its peak (lecture definition).

    The set is symmetric around c if mu(c - d) == mu(c + d) for every d, where
    c is the centre of the peak (the middle of the core). A reflected point
    that falls outside the universe counts as membership 0.

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray, optional): Universe values. If omitted, the positions
            0, 1, 2, ... are used as the universe.

    Returns:
        bool: True if the fuzzy set is symmetric around its peak.
    """
    if x is None:
        mu_arr = _validate_mu(mu)
        x_arr = np.arange(mu_arr.size, dtype=float)
    else:
        mu_arr, x_arr = _validate_mu_x(mu, x)
    if mu_arr.size <= 1:
        return True

    peak_pts = x_arr[np.isclose(mu_arr, mu_arr.max())]
    center = 0.5 * (peak_pts.min() + peak_pts.max())
    for value, degree in zip(x_arr, mu_arr):
        reflected = 2.0 * center - value
        matches = np.where(np.isclose(x_arr, reflected))[0]
        mirror = mu_arr[matches[0]] if len(matches) else 0.0
        if not np.isclose(degree, mirror):
            return False
    return True

def bandwidth(mu, x):
    """Calculate the discrete bandwidth as max(support) - min(support).

    Args:
        mu (np.ndarray): Membership values in [0, 1].
        x (np.ndarray): Universe of discourse values.

    Returns:
        float: Width of the discrete support, or 0.0 if support is empty.
    """
    pts = support(mu, x)
    if pts.size == 0:
        return 0.0
    return float(pts.max() - pts.min())
