import numpy as np


def support(mu, x):
    """Return universe values with membership greater than zero."""
    return x[mu > 0]


def core(mu, x):
    """Return universe values with membership equal to one."""
    return x[mu == 1]


def alpha_cut(mu, x, alpha):
    """Return universe values whose membership is >= alpha."""
    return x[mu >= alpha]


def strong_alpha_cut(mu, x, alpha):
    """Return universe values whose membership is > alpha."""
    return x[mu > alpha]


def cardinality(mu):
    """Return the sum of membership values."""
    return np.sum(mu)


def relative_cardinality(mu):
    """Return the average membership value."""
    return np.mean(mu)


def is_convex(mu):
    """Check whether the fuzzy set is convex."""
    for i in range(len(mu)):
        for j in range(i + 1, len(mu)):
            for k in range(i + 1, j):
                if mu[k] < min(mu[i], mu[j]):
                    return False
    return True


def is_symmetric(mu, x):
    """Check symmetry around the midpoint of the universe."""
    midpoint = (x[0] + x[-1]) / 2
    reflected_x = 2 * midpoint - x
    reflected_mu = np.interp(reflected_x, x, mu)
    return np.allclose(mu, reflected_mu)


def bandwidth(mu, x):
    """Return the width of the support."""
    points = support(mu, x)
    if len(points) == 0:
        return 0
    return points[-1] - points[0]
