# Neural Network from Scratch

A neural network built using only NumPy, trained to recognise handwritten digits (MNIST).

- Python 3
- NumPy (the network itself)
- Matplotlib (plots)

Phase 1: The maths behid neural network

1a: What a network does + the dense layer forward pass.

- A network is just what one would imagine as a junction of interconnected information. Here we are doing some calculation of the information and passing it into the next layer to get the output and then test the output with expected result and then give it a cost .
- If the cost is less , then it is favorable value so then we can adjust the weights and biases accordingly to get a proper and better result in future.
- What is a layer? It is the series of neurons where the information arrives and is then passed to the next layer.

1b: Activation functions (ReLU, softmax).

- ReLU is a good function to increase the Output rather than a sigmoid function, this is because any negative value is smudged to zero unlike sigmoid function.
- z = [-2.0, -0.5, 0.0, 1.5, 3.0]
  relu(z) = [ 0.0, 0.0, 0.0, 1.5, 3.0]

1c: The loss: how wrong is the network?

1d: Gradient descent: how a network learns.

1e: Backpropagation formulas.

🚧 Work in progress.

Made by HYDROS-74
