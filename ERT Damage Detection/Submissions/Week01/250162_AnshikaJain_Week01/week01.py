"""Week 1 assignment: least squares on a two-layer composite bar."""
import numpy as np


def design_matrix(x, d, L, J, offset=True):
    """Design matrix for unknowns [rho1, rho2, (v0)]."""
    x = np.asarray(x, dtype=float)
    col1 = J * np.maximum(d - x, 0.0)
    col2 = J * (L - np.maximum(x, d))
    cols = [col1, col2]
    if offset:
        cols.append(np.ones_like(x))
    return np.column_stack(cols)


def solve_normal(A, b):
    """Normal equations (A^T A) theta = A^T b via np.linalg.solve."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.linalg.solve(A.T @ A, A.T @ b)


def solve_lstsq(A, b):
    """Least squares via np.linalg.lstsq."""
    return np.linalg.lstsq(np.asarray(A, dtype=float),
                           np.asarray(b, dtype=float), rcond=None)[0]


def fit_bar(x, v, d, L, current, area, offset=True):
    """Estimate sigma1, sigma2 [S/m] and v0 [V] (0.0 if offset=False)."""
    J = current / area
    A = design_matrix(x, d, L, J, offset=offset)
    theta = solve_lstsq(A, v)
    return {"sigma1": float(1.0 / theta[0]),
            "sigma2": float(1.0 / theta[1]),
            "v0": float(theta[2]) if offset else 0.0}
