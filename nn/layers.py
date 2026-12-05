import numpy as np

# this is the dense layer
class Dense:

    def __init__(self, n_in, n_out):
        self.W = np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)
        self.b = np.zeros((1, n_out))

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b
    
    def backward(self, dZ):
        self.dW = self.X.T @ dZ  # have the same shape
        self.db = dZ.sum(axis=0, keepdims=True) # additon along the columns
        return dZ @ self.W.T
    