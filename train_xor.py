import numpy as np

from nn.layers import Dense
from nn.losses import SoftmaxCrossEntropy
from nn.network import Network
from nn.activations import ReLU, softmax

def main():
    np.random.seed(0)

    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y= np.array([0, 1, 1, 0])

    net = Network([Dense(2, 8), ReLU(), Dense(8, 2)], SoftmaxCrossEntropy())

    for step in range(2001):
        Z = net.forward(X)
        loss = net.loss.forward(Z, y)
        net.backward()
        net.step(lr=0.1)

        if step % 200 == 0:
            acc = (Z.argmax(axis=1) == y).mean()
            print(f"step {step:4d} loss {loss:.4f} accuracy {acc:.2f}")

    print("predictions: ", net.predict(X))
    print("probabilities: ")        
    print(softmax(net.forward(X).round(3)))


if __name__ == "__main__":
    main()
