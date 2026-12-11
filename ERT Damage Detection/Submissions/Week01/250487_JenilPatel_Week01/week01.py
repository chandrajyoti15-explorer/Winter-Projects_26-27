"""Week 1 assignment: least squares on a two-layer composite bar.

Fill in every function marked TODO. Do not change the function names or
signatures: they are tested automatically on hidden cases.

Copy this file to Submissions/Week01/<ID>_Week01/week01.py
(your ID is your data file name, e.g. 250123_AryanSharma)
"""
import numpy as np


def design_matrix(x, d, L, J, offset=True):
    arr = np.asarray(x,dtype=float)
    c1 = J*np.maximum(d-arr,0.0)
    c2 = J*(L-np.maximum(arr,d))
    if(offset==True):
        c3= np.ones_like(arr)
        return np.column_stack([c1,c2,c3])
    return np.column_stack([c1,c2])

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


def solve_normal(A, b):
    A1 = np.asarray(A,dtype=float)
    B= np.asarray(b,dtype=float)
    return np.linalg.solve(A1.T@A1,A1.T@B)
    """Solve min ||A theta - b|| with the normal equations (A^T A) theta = A^T b.
    Use np.linalg.solve, not lstsq or inv."""


def solve_lstsq(A, b):
    A1 = np.asarray(A,dtype=float)
    B= np.asarray(b,dtype=float)
    return np.linalg.lstsq(A1,B,rcond=None)[0]
    """Solve min ||A theta - b|| with np.linalg.lstsq."""
    


def fit_bar(x, v, d, L, current, area, offset=True):
    J = float(current) / float(area)
    X = design_matrix(x, d, L, J, offset)
    V = np.asarray(v, dtype=float)
    m = solve_lstsq(X, V)
    r1 = m[0]
    r2 = m[1]
    sigma1 = float(1.0 / r1)
    sigma2 = float(1.0 / r2)
    v0 = float(m[2]) if offset else 0.0
    return {"sigma1": sigma1, "sigma2": sigma2, "v0": v0}

    """Estimate the layer conductivities from probe voltages.

    Returns a dict with keys 'sigma1', 'sigma2' [S/m] and 'v0' [V]
    ('v0' must be 0.0 when offset=False). Use solve_lstsq.
    """
    
