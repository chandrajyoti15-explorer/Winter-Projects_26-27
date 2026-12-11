import numpy as np

from common import *
from week01 import design_matrix, fit_bar

offset_design = design_matrix(probe_positions, interface_position, bar_length, current_density, offset=True)
true_parameters = np.linalg.lstsq(offset_design, measured_voltage, rcond=None)[0]
noise_free_voltage = offset_design @ true_parameters

random_generator = np.random.default_rng(0)
number_of_datasets = 500


def sigma1_spread(noise_level):
    estimates = []
    for _ in range(number_of_datasets):
        fake_voltage = noise_free_voltage + random_generator.normal(0.0, noise_level, size=len(probe_positions))
        fit = fit_bar(probe_positions, fake_voltage, interface_position, bar_length, current, area, offset=True)
        estimates.append(fit["sigma1"])
    return np.std(estimates)


spread_normal_noise = sigma1_spread(noise_std)
spread_double_noise = sigma1_spread(2 * noise_std)
print("std of sigma1 at noise_std:", spread_normal_noise)
print("std of sigma1 at 2 * noise_std:", spread_double_noise)
print("ratio:", spread_double_noise / spread_normal_noise)