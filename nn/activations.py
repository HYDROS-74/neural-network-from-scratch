import numpy as np

class ReLU:
    """Sets the negtive values to zero and the positive values passes unchanged"""
    def forward(self, Z):
        self.Z = Z
        return np.maximum(0, Z)

    def backward(self, dA):
        return dA * (self.Z > 0)

def softmax(Z):
    """Responsibvle for turning the values into probailities and
    simultaneously taking care of huge values"""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)