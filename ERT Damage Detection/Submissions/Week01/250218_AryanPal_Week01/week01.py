"""Week 1 assignment: least squares on a two-layer composite bar."""
import numpy as np


def design_matrix(x, d, L, J, offset=True):
    """Return the least-squares design matrix for the two-layer bar.

    Columns: J*max(d-x,0), J*(L-max(x,d)), and (if offset) a column of ones.
    """
    x = np.asarray(x, dtype=float)
    c1 = J * np.maximum(d - x, 0.0)
    c2 = J * (L - np.maximum(x, d))
    cols = [c1, c2]
    if offset:
        cols.append(np.ones_like(x))
    return np.column_stack(cols)


def solve_normal(A, b):
    """Solve min ||A theta - b|| with the normal equations."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.solve(A.T @ A, A.T @ b)


def solve_lstsq(A, b):
    """Solve min ||A theta - b|| with np.linalg.lstsq."""
    return np.linalg.lstsq(np.asarray(A, dtype=float), np.asarray(b, dtype=float), rcond=None)[0]


def fit_bar(x, v, d, L, current, area, offset=True):
    """Estimate layer conductivities (and optional offset) from probe voltages."""
    J = current / area
    A = design_matrix(x, d, L, J, offset=offset)
    theta = solve_lstsq(A, v)
    return {
        "sigma1": float(1.0 / theta[0]),
        "sigma2": float(1.0 / theta[1]),
        "v0": float(theta[2]) if offset else 0.0,
    }
