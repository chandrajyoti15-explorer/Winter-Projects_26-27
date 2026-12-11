from sklearn.linear_model import LinearRegression

from common import *
from week01 import design_matrix, fit_bar

design = design_matrix(probe_positions, interface_position, bar_length, current_density, offset=False)
model = LinearRegression()
model.fit(design, measured_voltage)

print("sklearn coef_:", model.coef_)
print("sklearn intercept_:", model.intercept_)
print("sklearn sigma1, sigma2:", 1 / model.coef_[0], 1 / model.coef_[1])
print("mine, no offset:  ", fit_bar(probe_positions, measured_voltage, interface_position, bar_length, current, area, offset=False))
print("mine, with offset:", fit_bar(probe_positions, measured_voltage, interface_position, bar_length, current, area, offset=True))