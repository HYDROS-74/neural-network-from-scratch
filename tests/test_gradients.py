import numpy as np

from nn.layers import Dense
from nn.activations import ReLU
from nn.losses import SoftmaxCrossEntropy

def build(): #building the matrices
    np.random.seed(0)
    X = np.random.randn(6,4)
    y = np.random.randint(0, 3, 6)
    layers = [Dense(4, 5), ReLU(), Dense(5, 3)]
    return X, y, layers, SoftmaxCrossEntropy()

def forward_loss(X, y, layers, loss_fn):
    out  = X
    for layer in layers:
        out = layer.forward(out)
    return loss_fn.forward(out, y)    


def backward(layers, loss_fn):
    grad = loss_fn.backward()
    for layer in reversed(layers):
        grad = layer.backward(grad)
    

def numerical_grad(param, X, y, layers, loss_fn, eps=1e-5):
    num = np.zeros_like(param)
    for i in range(param.shape[0]):
        for j in range(param.shape[1]):
            old = param[i, j]
            param[i, j] = old + eps
            L_plus = forward_loss(X, y, layers, loss_fn)
            param[i ,j] = old - eps
            L_minus = forward_loss(X, y, layers, loss_fn)
            param[i, j] = old
            num[i, j] = (L_plus - L_minus) / (2 * eps)
    return num

def test_gradients_match():
    X, y, layers, loss_fn = build()
    forward_loss(X, y, layers, loss_fn)
    backward(layers, loss_fn)
    for layer in (layers[0], layers[2]):
        for param, analytic in ((layer.W, layer.dW), (layer.b, layer.db)):
            numeric = numerical_grad(param, X, y, layers, loss_fn)
            assert np.allclose(analytic, numeric, atol=1e-6)

def test_random_guess_loss():
    np.random.seed(0)
    Z = np.random.randn(64, 10) * 0.01
    y = np.random.randint(0, 10, 64)
    loss = SoftmaxCrossEntropy().forward(Z, y)
    assert abs(loss - np.log(10)) < 0.05

