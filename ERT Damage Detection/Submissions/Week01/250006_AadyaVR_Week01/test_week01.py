import os
import numpy as np
from week01 import fit_bar

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
D = np.load(os.path.join(BASE_DIR, "250006_AadyaR.npz"))

result = fit_bar(
    D["x"],
    D["v"],
    float(D["d"]),
    float(D["L"]),
    float(D["current"]),
    float(D["area"]),
    offset=True
)

print(result)