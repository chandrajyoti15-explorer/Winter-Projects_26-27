"""Week 1 assignment: least squares on a two-layer composite bar.

Fill in every function marked TODO. Do not change the function names or
signatures: they are tested automatically on hidden cases.

Copy this file to Submissions/Week01/<ID>_Week01/week01.py
(your ID is your data file name, e.g. 250123_AryanSharma)
"""
import numpy as np


def design_matrix(x, d, L, J, offset=True):
    """Return the least-squares design matrix for the two-layer bar.

    Unknowns (in this order): rho1 = 1/sigma1, rho2 = 1/sigma2 and, if offset=True, v0.
    Column 1: J * max(d - x, 0)
    Column 2: J * (L - max(x, d))
    Column 3: all ones (only if offset=True)
    Hint: np.maximum and np.column_stack.
    x  : probe positions [m], any order
    d  : interface position [m]
    L  : bar length [m]; the end x = L is grounded
    J  : current density I/A [A/m^2]
    Returns an array of shape (len(x), 2) or (len(x), 3).
    """
    x = np.asarray(x, dtype=float)
    col1 = J * np.maximum(d - x, 0)
    col2 = J * (L - np.maximum(x, d))

    if offset:
        A = np.column_stack((col1, col2, np.ones_like(x)))
    else:
        A = np.column_stack((col1, col2))

    return A


def solve_normal(A, b):
    """Solve min ||A theta - b|| with the normal equations (A^T A) theta = A^T b.
    Use np.linalg.solve, not lstsq or inv."""
    """Solve least squares using the normal equations."""

    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    theta = np.linalg.solve(A.T @ A, A.T @ b)

    return theta


def solve_lstsq(A, b):
    """Solve min ||A theta - b|| with np.linalg.lstsq."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)

    theta = np.linalg.lstsq(A, b, rcond=None)[0]

    return theta


def fit_bar(x, v, d, L, current, area, offset=True):
    """Estimate the layer conductivities from probe voltages.

    Returns a dict with keys 'sigma1', 'sigma2' [S/m] and 'v0' [V]
    ('v0' must be 0.0 when offset=False). Use solve_lstsq.
    """

    J = current / area
    A = design_matrix(x, d, L, J, offset=offset)
    theta = solve_lstsq(A, v)

    rho1 = theta[0]
    rho2 = theta[1]

    sigma1 = 1.0 / rho1
    sigma2 = 1.0 / rho2

    if offset:
        v0 = float(theta[2])
    else:
        v0 = 0.0

    return {
        "sigma1": float(sigma1),
        "sigma2": float(sigma2),
        "v0": v0
    }
