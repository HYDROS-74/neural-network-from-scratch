import numpy as np

from nn.network import Network
from nn.layers import Dense
from nn.losses import SoftmaxCrossEntropy
from nn.activations import ReLU

def make_net():
    np.random.seed(0)
    return Network([Dense(2, 8), ReLU(), Dense(8, 2)], SoftmaxCrossEntropy())

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype = float)
y = np.array([0, 1, 1, 0])

def test_predict_shape():
    net = make_net()
    assert net.predict(X).shape == (4,)

def test_one_step_lowers_loss():
    net = make_net()
    before = net.loss.forward(net.forward(X), y)
    net.backward()
    net.step(lr=0.1)
    after = net.loss.forward(net.forward(X), y)
    assert after < before

def test_xor_soved():
    net = make_net()
    for _ in range(2000):
        net.loss.forward(net.forward(X), y)
        net.backward()
        net.step(lr=0.1)
    assert (net.predict(X) == y).all()