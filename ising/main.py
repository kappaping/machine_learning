import numpy as np
import joblib
import sys
sys.path.append("../neural_network")
import machines
import matplotlib.pyplot as plt




# Generate and normalize training data.

data = joblib.load("../../../research/data/monte_carlo/data_ising_16x16")
data = data[:-1]

T_all = []
sample_all = []
for data_point in data:
    T, sample = data_point
    for state in sample:
        state = state.reshape(-1)
#        state = state / np.linalg.norm(state)
        sample_all.append(state)
        T_all.append(T)
X = np.array(sample_all)

print(X.shape)
# Size of input layer.
size_input = X.shape[1]
# Size of output layer.
size_latent = 2
# Sizes of hidden layers.
sizes_hidden = []
size = size_input
while size > size_latent:
    sizes_hidden += [size] 
    size = size // 2
# Type of output activation function.
activation_hidden = "tanh"
activation_output = "tanh"

model = machines.autoencoder(size_input, sizes_hidden, size_latent, activation_hidden, activation_output)

num_epoch = 1000
model.run_training(X, num_epoch=num_epoch)


# Test the result.

x_latent, y_latent = model.generate_data_latent(X).T.tolist()

plt.scatter(x_latent, y_latent, c=T_all, cmap="coolwarm")
plt.savefig("fig_ml.pdf")
plt.show()






