import numpy as np


def trimf(x, a, b, c):
    """Triangular membership function for scalars or arrays with a <= b <= c."""
    if not (a <= b <= c):
        raise ValueError("Parameters must satisfy a <= b <= c")
    x = np.asarray(x, dtype=float)
    rising = (x - a) / (b - a) if b != a else np.ones_like(x)
    falling = (c - x) / (c - b) if c != b else np.ones_like(x)
    y = np.where(x < b, rising, falling)
    y = np.where((x < a) | (x > c), 0.0, y)
    return np.clip(y, 0.0, 1.0)


def trapmf(x, a, b, c, d):
    """Trapezoidal membership function for scalars or arrays with a <= b <= c <= d."""
    if not (a <= b <= c <= d):
        raise ValueError("Parameters must satisfy a <= b <= c <= d")
    x = np.asarray(x, dtype=float)
    rising = (x - a) / (b - a) if b != a else np.ones_like(x)
    falling = (d - x) / (d - c) if d != c else np.ones_like(x)
    y = np.where(x < b, rising, np.where(x <= c, 1.0, falling))
    y = np.where((x < a) | (x > d), 0.0, y)
    return np.clip(y, 0.0, 1.0)


def gaussmf(x, mean, sigma):
    """Vectorized Gaussian membership function with positive sigma."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x = np.asarray(x, dtype=float)
    return np.exp(-((x - mean) ** 2) / (2.0 * sigma ** 2))


def membership_degree(x_value, mf_type, params):
    """Return the scalar membership degree for a single point and MF type."""
    functions = {
        "trimf": (trimf, 3),
        "trapmf": (trapmf, 4),
        "gaussmf": (gaussmf, 2),
    }
    key = str(mf_type).strip().lower()
    if key not in functions:
        raise ValueError(f"Unknown mf_type '{mf_type}'. Choose from: {', '.join(functions)}")
    func, n_params = functions[key]
    if len(params) != n_params:
        raise ValueError(f"{key} needs {n_params} parameters, got {len(params)}")
    return float(func(x_value, *params))
