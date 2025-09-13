import network_structure
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader




class regressor(nn.Module):
    def __init__(self, size_input, sizes_hidden, size_output, activation_hidden="relu", activation_output="linear"):
        """
        Constructor of a regressor model.
        """

        super(regressor, self).__init__()

        self.network = network_structure.mlp(size_input, sizes_hidden, size_output, activation_hidden=activation_hidden, activation_output=activation_output)


    def forward(self, x):
        return self.network(x)


    def run_training(self, X_data, Y_data, train_size=0.7, type_loss="mse", type_optimizer="sgd", learning_rate=0.001, num_epoch=1000):
        run_training(self, X_data, Y_data, train_size=train_size, type_loss=type_loss, type_optimizer=type_optimizer, learning_rate=learning_rate, num_epoch=num_epoch)


    def generate_data(self, x):
        return generate_data(self, x)




class autoencoder(nn.Module):
    def __init__(self, size_input, sizes_hidden, size_latent, activation_hidden="relu", activation_output="linear"):
        """
        Constructor of an autoencoder model.
        """

        super(autoencoder, self).__init__()

        self.encoder = network_structure.mlp(size_input, sizes_hidden, size_latent, activation_hidden=activation_hidden, activation_output="linear")
        sizes_hidden_decoder = sizes_hidden.copy()
        sizes_hidden_decoder.reverse()
        self.decoder = network_structure.mlp(size_latent, sizes_hidden_decoder, size_input, activation_hidden=activation_hidden, activation_output=activation_output)


    def forward(self, x):
        latent_representation = self.encoder(x)
        return self.decoder(latent_representation)


    def run_training(self, X_data, train_size=0.7, type_loss="mse", type_optimizer="sgd", learning_rate=0.001, num_epoch=1000):
        run_training(self, X_data, X_data, train_size=train_size, type_loss=type_loss, type_optimizer=type_optimizer, learning_rate=learning_rate, num_epoch=num_epoch)


    def generate_data_latent(self, x):
        return generate_data(self.encoder, x)




# ----------
# Training and testing.
# ----------


def run_training(model, X_data, Y_data, train_size=0.7, batch_size=32, type_loss="mse", type_optimizer="sgd", learning_rate=0.001, num_epoch=1000):
    if type_loss == "mse":
        loss_function = nn.MSELoss()
    if type_optimizer == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    # Device configuration.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Using device: {device}")

    # Split the data into training and testing sets.
    X_train, X_test, Y_train, Y_test = train_test_split(X_data, Y_data, train_size=train_size)
    X_train = torch.from_numpy(X_train).float()
    X_test = torch.from_numpy(X_test).float()
    Y_train = torch.from_numpy(Y_train).float()
    Y_test = torch.from_numpy(Y_test).float()

    # Create TensorDatasets and DataLoaders.
    print(f"Batch size = {batch_size}")

    dataset_train = TensorDataset(X_train, Y_train)
    loader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True)
    dataset_test = TensorDataset(X_test, Y_test)
    loader_test = DataLoader(dataset_test, batch_size=batch_size, shuffle=False)

    # Start training.
    print("Start training")

    for epoch in range(num_epoch):
        model.train()
        loss_train = 0.

        for i, (X_input, Y_input) in enumerate(loader_train):
            X_input, Y_input = X_input.to(device), Y_input.to(device)
            # Zero the parameter gradients.
            optimizer.zero_grad()
            # Forward pass.
            Y_output = model(X_input)
            # Calculate the loss.
            loss = loss_function(Y_input, Y_output)
            # Backward propagation for gradient computation.
            loss.backward()
            # Optimization.
            optimizer.step()
            loss_train += loss.item()

        # Calculate training accuracy.
        loss_train_avg = loss_train / len(loader_train)
    
        # Evaluation on test dataset.
        model.eval()
        loss_test = 0.

        with torch.no_grad():
            for X_input, Y_input in loader_test:
                X_input, Y_input = X_input.to(device), Y_input.to(device)
                Y_output = model(X_input)
                loss = loss_function(Y_input, Y_output)
                loss_test += loss.item()

            loss_test_avg = loss_test / len(loader_test)

        print(f"Epoch [{epoch + 1}/{num_epoch}]: Training loss = {loss_train_avg}, test loss = {loss_test_avg}")


def generate_data(model, X):
    device = list(model.named_parameters())[0][1].device
    print(f"Using device: {device}")
    X_tensor = torch.from_numpy(X).float()
    X_tensor = X_tensor.to(device)
    Y_tensor = model(X_tensor)
    Y_tensor = Y_tensor.cpu()
    Y = Y_tensor.detach().numpy()
    return Y

