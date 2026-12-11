from pathlib import Path

import numpy as np

DATA_PATH = "/workspaces/Winter-Projects_26-27/ERT Damage Detection/Assignments/Week01/data/250973_SanathKoundinya.npz"
FIGURES_DIR = Path(__file__).parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

data = np.load(DATA_PATH)
probe_positions = data["x"]
measured_voltage = data["v"]
interface_position = float(data["d"])
bar_length = float(data["L"])
current = float(data["current"])
area = float(data["area"])
noise_std = float(data["noise_std"])
current_density = current / area