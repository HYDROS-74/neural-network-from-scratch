class Network:
    def __init__(self, layers, loss):
        self.layers = layers
        self.loss = loss    

    def forward(self, X):
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self):
        grad = self.loss.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def step(self, lr):
        for layer in self.layers:
            if hasattr(layer, "W"):
                layer.W -= lr * layer.dW
                layer.b -= lr * layer.db

    def predict(self, X):
        return self.forward(X).argmax(axis=1)
    