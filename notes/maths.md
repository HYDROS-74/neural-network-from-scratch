# The Maths behind the neurons

- What they compute is the formula of matrices using numpy.
- Z = X @ W + b
- @ means the matrix multiplication and `b` is the bias.

## Worked Example

X = [[1, 2, 3], [0, 1, 0]]
W = [[1, 0], [0, 1], [1, -1]]
b= [0.5, -1]

Z = X @ W + b

Z = [[4, -1], [0, 1]] + [0.5, -1]

- so numpy and real matrix addition is different in the above case.

Z = [[4.5, -0.5], [-1, 0.]]
