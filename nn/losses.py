import numpy as np
from nn.activations import softmax

class SoftmaxCrossEntropy:
    """This part is where the hot-encoding happens and
    then the average cross-entropy loss is calculated"""

    def forward(self, Z, y):
        self.P = softmax(Z)
        self.y = y
        n= len(y)
        correct = self.P[np.arange(n), y]
        return np.mean(-np.log(correct + 1e-12))
    

    def backward(self):
        n = len(self.y)
        Y =np.zeros_like(self.P)
        Y[np.arange(n), self.y] = 1
        return (self.P - Y) / n