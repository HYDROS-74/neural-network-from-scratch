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
- `b` has one value per neuron (per column), so NumPy adds the whole `[0.5, -1]` to every row. This is called broadcasting.

Z = [[4.5, -2], [0.5, 0.]]

## The functions used for the neurons.

### Why we need activation functions

Without an activation between layers, two Dense layers collapse into one: (X @ W1) @ W2 = X @ (W1 @ W2). The network could then only learn straight lines. A non-linear function between layers stops this collapse, so the network can learn complex shapes.

### ReLU function

ReLU is a better function to use rather than sigmoid, as it squishes any negative value to 0 and lets positive values pass through unchanged. Unlike sigmoid, its slope does not shrink towards 0 for big positive values, so the network trains faster.

- relu(z) = max(0,z)
- Example: z = [-2.0, -0.5, 0.0, 1.5, 3.0] gives relu(z) = [0.0, 0.0, 0.0, 1.5, 3.0]
- Derivative (needed for backprop): 1 if z > 0, else 0
- ReLU is only used between hidden layers, never on the final output.

### Softmax function

Softmax function is used to convert scores to probabilities when the last layer's 10 outputs comes out. The scores can be negative and when added up doesnt give much meaning.

- Softmax tackles this by turning them into to probabilties from the scores (they are positive and they add up to 1).
- How is it possible? softmax(z)ᵢ = e^(zᵢ) / Σⱼ e^(zⱼ)

- softmax([1, 2, 3]) give e<sup>1</sup> = 2.718, e<sup>2</sup> = 7.389 , e<sup>3</sup> = 20.086.
  Then softmax returns the probability of each number i.e e^(zᵢ) / Σⱼ e^(zⱼ) and the output is [0.09, 0.24, 0.67].

### Worked example

```python
Z = np.array([[1.0, 2.0, 3.0],
              [1.0, 1.0, 1.0]])
E = np.exp(Z)
E.sum(axis=1)
E.sum(axis=1, keepdims=True)
P = E / E.sum(axis=1, keepdims=True)
P
P.sum(axis=1)
```

- axis = 1 was used to keep the sum along the rows, and i axis = 0 then it would be along the columns.
- keepdims = True keeps its shape (2, 1), so dividng the broadcasts each row by its own total. And without it the shape would be (2,)

_Important part about large numbers in array_
suppose if the value in the array was 2000, which when raised for e , it would be e<sup>2000</sup>, which is too big to store. NumPy returns `inf` with an overflow warning, and then `inf / inf` gives `nan`. Nothing crashes, but training silently breaks.

- So a way to solve this is to reduce its value by shifting its value i.e array - array.max().
- This is allowed because e^(z - c) = e^z / e^c, and the e^c cancels between the top and bottom of the fraction.

```python
big = np.array([1000.0, 1001.0, 1002.0])
np.exp(big) / np.exp(big).sum()
shifted = big - big.max()
shifted
np.exp(shifted) / np.exp(shifted).sum()
```

so shifted = [-2, -1, 0] and will have the same probabilities as softmax([1, 2, 3])

## To calculate the cost from the probabilities using Cross-Entropy loss.

After learning the softmax function , we are at the final batch output. Here the probabilities are found. First the loss measures how wrong they are, and then backpropagation uses the loss to work out how to adjust the weights.

So we now know which is the undesirable output, but how will the computer know that, so therefore a cost is introduced. Where if it gets a high cost, it is punished and vice versa.

To measure the cost a simple formula consisting of logarithms is used (gradient descent is what reduces it).
L = −log(p_correct)
Then the mean is calculated by;
L = mean( −log(p_correct for each example) )

### Worked example

p=[[0.1, 0.2, 0.7], [0.3, 0.6, 0.1]]
y = [2, 0]

Here the probabilties are already given to us, now we need to figure it out.

Then to choose the probabilities from p, you need to look at the first row (row 0) and choose the p[0, 2] element (the 2 comes from `y`), which is 0.7.
So the next element is in the next row (row 1) and the next value is the p[1, 0] element (0 comes from `y` again), which is 0.3.

In NumPy this is done in one step, without a loop: `p[np.arange(len(y)), y]` gives [0.7, 0.3].

Suppose we have more y values: the number of rows of `p` must equal the length of `y` (one label per example).

So now we got the vals and now using -ln on each of them we get [0.3567...] and [1.203972...], then we find the avg. of them .
L = (0.357 + 1.204)/2 = 0.780
