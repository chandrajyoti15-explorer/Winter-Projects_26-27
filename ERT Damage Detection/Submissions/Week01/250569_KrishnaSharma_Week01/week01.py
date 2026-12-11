"""Week 1 assignment: least squares on a two-layer composite bar."""
import numpy as np


def design_matrix(x, d, L, J, offset=True):
    """Build columns for rho1, rho2, and optionally the constant voltage offset."""
    x = np.asarray(x, dtype=float)
    col1 = J * np.maximum(d - x, 0)
    col2 = J * (L - np.maximum(x, d))
    if offset:
        return np.column_stack((col1, col2, np.ones_like(x)))
    return np.column_stack((col1, col2))


def solve_normal(A, b):
    """Solve the least-squares normal equations (A.T @ A) theta = A.T @ b."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.solve(A.T @ A, A.T @ b)


def solve_lstsq(A, b):
    """Solve the least-squares problem using numpy.linalg.lstsq."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_bar(x, v, d, L, current, area, offset=True):
    """Fit the bar and return conductivities [S/m] and voltage offset [V]."""
    J = current / area
    A = design_matrix(x, d, L, J, offset=offset)
    theta = solve_lstsq(A, v)
    rho1, rho2 = theta[:2]
    v0 = float(theta[2]) if offset else 0.0
    return {
        "sigma1": float(1.0 / rho1),
        "sigma2": float(1.0 / rho2),
        "v0": v0,
    }
