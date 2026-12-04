import numpy as np

np.random.seed(0)

def softmax(Z):
    Z = Z - Z.max(axis=1,keepdims=True)
    E = np.exp(Z)
    return E/E.sum(axis=1, keepdims=True)

def loss_func(W, b, X , y):
    P = softmax(X @ W + b)
    n = len(y)
    return np.mean(-np.log(P[np.arange(n), y] + 1e-12))

X = np.random.randn(4,3)
y = np.array([0, 2, 1, 2])
W = np.random.randn(3,3) * 0.1
b = np.zeros(3)

n = len(y)
P = softmax(X @ W + b)
Y = np.zeros_like(P)
Y[np.arange(n), y] = 1
dZ = (P - Y) / n
dW = X.T @ dZ
db = dZ.sum(axis=0)

# ---- 2. gradient by nudging each weight ----
eps = 1e-5
num_dW = np.zeros_like(W)
for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        W[i, j] += eps
        L_plus = loss_func(W, b, X, y)
        W[i, j] -= 2 * eps
        L_minus = loss_func(W, b, X, y)
        W[i, j] += eps
        num_dW[i, j] = (L_plus - L_minus) / (2 * eps)

# ---- 3. compare ----
print("backprop dW:\n", dW)
print("numerical dW:\n", num_dW)
print("max difference:", np.abs(dW - num_dW).max())