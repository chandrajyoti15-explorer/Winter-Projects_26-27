import numpy as np
def design_matrix(x, d, L, J, offset=True):
    x = np.asarray(x)
    col1 = J * np.maximum(d - x, 0)
    col2 = J * (L - np.maximum(x, d))

    if offset:
        col3 = np.ones(len(x))
        return np.column_stack((col1, col2, col3))

    return np.column_stack((col1, col2))

def solve_normal(A, b):
    return np.linalg.solve(A.T @ A, A.T @ b)
  
def solve_lstsq(A, b):
    return np.linalg.lstsq(A, b, rcond=None)[0]
  
def fit_bar(x, v, d, L, current, area, offset=True):
    J = current / area

    A = design_matrix(x, d, L, J, offset)
    theta = solve_lstsq(A, v)

    rho1 = theta[0]
    rho2 = theta[1]

    sigma1 = 1 / rho1
    sigma2 = 1 / rho2

    if offset:
        v0 = theta[2]
    else:
        v0 = 0.0
    return {
        "sigma1": sigma1,
        "sigma2": sigma2,
        "v0": v0
    }
