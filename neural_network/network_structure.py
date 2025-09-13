"""
Network structure module.
"""


import torch.nn as nn
import torch.nn.init as init




class mlp(nn.Module):
    """
    A class of MLP model.
    """

    def __init__(self, size_input, sizes_hidden, size_output, activation_hidden="relu", activation_output="linear"):
        """
        Constructor of a MLP structure.
        """

        super(mlp, self).__init__()

        layers = []
        if activation_hidden == "relu":
            activation = nn.ReLU()
        elif activation_hidden == "tanh":
            activation = nn.Tanh()
        # Add the input layer and the first hidden layer.
        layers.append(nn.Linear(size_input, sizes_hidden[0]))
        layers.append(activation)
        # Add the hidden layers.
        for i in range(len(sizes_hidden) - 1):
            layers.append(nn.Linear(sizes_hidden[i], sizes_hidden[i + 1]))
            layers.append(activation)
        # Add the output layer.
        layers.append(nn.Linear(sizes_hidden[-1], size_output))
        if activation_output == "linear":
            pass
        elif activation_output == "relu":
            layers.append(nn.ReLU())
        elif activation_output == "tanh":
            layers.append(nn.Tanh())
        elif activation_output == "sigmoid":
            layers.append(nn.Sigmoid())

        # Combine all layers into a sequential module.
        self.network = nn.Sequential(*layers)
        
        print("Initialization: He normal")
        self.apply(self.initialize_he_normal)

        print(self)


    def forward(self, x):
        """
        Forward function: Defines the forward pass from an input to an output.
        """
        return self.network(x)


    def initialize_he_normal(self, m):
        if isinstance(m, nn.Linear):
            init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                init.constant_(m.bias, 0)




