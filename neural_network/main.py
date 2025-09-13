import numpy as np
import matplotlib.pyplot as plt
import machines




def my_function(x):
    y = (x**2 + x + 1) / 100
    return y


# Size of input layer.
size_input = 1
# Sizes of hidden layers.
sizes_hidden = [3, 3, 3]
# Size of output layer.
size_output = 1
# Type of output activation function.
activation_output = "linear"

model = machines.regressor(size_input, sizes_hidden, size_output)

# Generate and normalize training data.
x_min, x_max, num_data = -10, 10, 100
x = np.random.uniform(x_min, x_max, num_data)
y = my_function(x)
x_normalized = 2 * (x - x_min) / (x_max - x_min) - 1
x_normalized = np.array([x_normalized]).T
y = np.array([y]).T

model.run_training(x_normalized, y)


# Test the result.

x_plot = np.linspace(x_min, x_max, 100)
y_curve = my_function(x_plot)
x_normalized = 2 * (x_plot - x_min) / (x_max - x_min) - 1
x_normalized = np.array([x_normalized]).T

y_plot_predicted = model.generate_data(x_normalized)

plt.plot(x_plot, y_curve, c="b")
plt.scatter(x, y, c="g")
plt.plot(x_plot, y_plot_predicted, c="r")
plt.show()







