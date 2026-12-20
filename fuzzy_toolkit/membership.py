import numpy as np


def trimf(x, a, b, c):
    """Triangular membership function returning a NumPy ndarray with x's shape."""
    if not (a <= b <= c):
        raise ValueError("Parameters must satisfy a <= b <= c")
    x_arr = np.asarray(x, dtype=np.float64)
    rising = np.ones_like(x_arr, dtype=np.float64)
    falling = np.ones_like(x_arr, dtype=np.float64)
    if b != a:
        rising = np.divide(x_arr - a, b - a, out=np.zeros_like(x_arr, dtype=np.float64), where=(b - a) != 0)
    if c != b:
        falling = np.divide(c - x_arr, c - b, out=np.zeros_like(x_arr, dtype=np.float64), where=(c - b) != 0)
    y = np.where(x_arr < b, rising, falling)
    y = np.where((x_arr < a) | (x_arr > c), 0.0, y)
    return np.asarray(np.clip(y, 0.0, 1.0), dtype=np.float64)


def trapmf(x, a, b, c, d):
    """Trapezoidal membership function returning a NumPy ndarray with x's shape."""
    if not (a <= b <= c <= d):
        raise ValueError("Parameters must satisfy a <= b <= c <= d")
    x_arr = np.asarray(x, dtype=np.float64)
    rising = np.ones_like(x_arr, dtype=np.float64)
    falling = np.ones_like(x_arr, dtype=np.float64)
    if b != a:
        rising = np.divide(x_arr - a, b - a, out=np.zeros_like(x_arr, dtype=np.float64), where=(b - a) != 0)
    if d != c:
        falling = np.divide(d - x_arr, d - c, out=np.zeros_like(x_arr, dtype=np.float64), where=(d - c) != 0)
    y = np.where(x_arr < b, rising, np.where(x_arr <= c, 1.0, falling))
    y = np.where((x_arr < a) | (x_arr > d), 0.0, y)
    return np.asarray(np.clip(y, 0.0, 1.0), dtype=np.float64)


def gaussmf(x, mean, sigma):
    """Gaussian membership function returning a NumPy ndarray with x's shape."""
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    x_arr = np.asarray(x, dtype=np.float64)
    return np.asarray(np.exp(-((x_arr - mean) ** 2) / (2.0 * sigma ** 2)), dtype=np.float64)


def membership_degree(x_value, mf_type, params):
    """Return the scalar membership degree as float for a single point and MF type."""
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
    result = func(x_value, *params)
    return float(np.asarray(result).item())
