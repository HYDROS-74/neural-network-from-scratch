# The Maths behind the neurons

- What a layer of neurons computes is one matrix formula, done with NumPy:
- Z = X @ W + b
- `@` means matrix multiplication and `b` is the bias.
  - `X` = the inputs. One row per example, one column per input feature.
  - `W` = the weights. One column per neuron.
  - `b` = the bias. One number per neuron, added after the multiplication.
  - `Z` = the raw scores that come out. One row per example, one column per neuron.
- Why: the multiplication lets every neuron look at every input at once, and the bias lets a neuron shift its output up or down even when the inputs are 0.

## Worked Example

```python
X = [[1, 2, 3], [0, 1, 0]]   # 2 examples, 3 inputs each  -> shape (2, 3)
W = [[1, 0], [0, 1], [1, -1]] # 3 inputs, 2 neurons        -> shape (3, 2)
b = [0.5, -1]                 # one bias per neuron        -> shape (2,)
```

Z = X @ W + b

First the multiplication. Each answer = a row of X times a column of W, multiplied number by number and added up:

- row 0, column 0: 1·1 + 2·0 + 3·1 = 4
- row 0, column 1: 1·0 + 2·1 + 3·(−1) = −1
- row 1, column 0: 0·1 + 1·0 + 0·1 = 0
- row 1, column 1: 0·0 + 1·1 + 0·(−1) = 1

Z =  [ [4, -1], [0, 1] ] + [0.5, -1]

- In normal maths you can't add a (2, 2) matrix and a list of 2 numbers, but NumPy can.
- `b` has one value per neuron (per column), so NumPy adds the whole `[0.5, -1]` to every row. This is called **broadcasting** (NumPy quietly copies the smaller array so the shapes match).

Z = [ [4.5, -2], [0.5, 0] ]

## The functions used for the neurons

### Why we need activation functions

Without an activation between layers, two Dense layers collapse into one: (X @ W1) @ W2 = X @ (W1 @ W2). The network could then only learn straight lines. A non-linear function (one whose graph is not a straight line) between layers stops this collapse, so the network can learn complex shapes.

### ReLU function

ReLU is a better choice than sigmoid for hidden layers. It squishes any negative value to 0 and lets positive values pass through unchanged. Unlike sigmoid, its slope does not shrink towards 0 for big positive values, so the network trains faster.

- relu(z) = max(0, z)
- Example: z = [-2.0, -0.5, 0.0, 1.5, 3.0] gives relu(z) = [0.0, 0.0, 0.0, 1.5, 3.0]
- Derivative (the slope: how much the output moves if you nudge the input a little), needed for backprop: 1 if z > 0, else 0
  - Same example: slopes = [0, 0, 0, 1, 1]
- Why: a positive number goes straight through (slope 1), a negative number is stuck at 0 so nudging it changes nothing (slope 0).
- ReLU is only used between hidden layers, never on the final output.

### Softmax function

Softmax is used to convert the last layer's 10 output scores into probabilities. These raw scores (sometimes called **logits**) can be negative, and adding them up doesn't give anything meaningful.

- Softmax tackles this by turning the scores into probabilities (all positive and they add up to 1).
- How is it possible? softmax(z)ᵢ = e^(zᵢ) / Σⱼ e^(zⱼ)
  - In words: raise e to each score (always gives a positive number), then divide each one by the total.
- Example: softmax([1, 2, 3])
  - e<sup>1</sup> = 2.718, e<sup>2</sup> = 7.389, e<sup>3</sup> = 20.086, total = 30.193
  - 2.718 / 30.193 = 0.09, 7.389 / 30.193 = 0.24, 20.086 / 30.193 = 0.67
  - Output: [0.09, 0.24, 0.67], which adds up to 1.
- Why e<sup>z</sup>: it is always positive, and a bigger score always gets a bigger share.

### Worked example

```python
Z = np.array([[1.0, 2.0, 3.0],
              [1.0, 1.0, 1.0]])
E = np.exp(Z)
E.sum(axis=1)                  # [30.193, 8.155]  shape (2,)
E.sum(axis=1, keepdims=True)   # same numbers, shape (2, 1)
P = E / E.sum(axis=1, keepdims=True)
P                              # [[0.09, 0.24, 0.67], [0.333, 0.333, 0.333]]
P.sum(axis=1)                  # [1., 1.]
```

- `axis=1` adds along each row (one total per example). With `axis=0` it would add down each column instead.
- `keepdims=True` keeps the shape as (2, 1), so dividing broadcasts each row by its own total. Without it the shape would be (2,), and NumPy would line the totals up with the columns instead of the rows, which is wrong (or an error).
- Note row 2: equal scores give equal probabilities (1/3 each).

_Important part about large numbers in the array_

Suppose a value in the array was 2000. Raising e to it gives e<sup>2000</sup>, which is too big to store. NumPy returns `inf` with an overflow warning, and then `inf / inf` gives `nan` (not a number). Nothing crashes, but training silently breaks.

- A way to solve this is to shift the values down first: array - array.max().
- This is allowed because e^(z - c) = e^z / e^c, and the e^c cancels between the top and bottom of the fraction.
- Why it works: after the shift the biggest value is 0, so the biggest e<sup>z</sup> is e<sup>0</sup> = 1. Nothing can overflow.

```python
big = np.array([1000.0, 1001.0, 1002.0])
np.exp(big) / np.exp(big).sum()          # [nan, nan, nan]  (overflow)
shifted = big - big.max()
shifted                                  # [-2., -1., 0.]
np.exp(shifted) / np.exp(shifted).sum()  # [0.09, 0.24, 0.67]
```

So shifted = [-2, -1, 0] gives the same probabilities as softmax([1, 2, 3]), because both lists have the same gaps between their numbers.

## To calculate the cost from the probabilities using Cross-Entropy loss

After softmax we have the probabilities for the whole **batch** (the group of examples we push through the network together). First the loss measures how wrong they are, and then backpropagation uses the loss to work out how to adjust the weights.

We know which output is the right one, but the computer needs a single number that says how bad its guess was. That number is the **cost** (or loss). A high cost means a bad guess and gets "punished"; a low cost means a good guess.

To measure the cost a simple formula with logarithms is used (gradient descent is what later makes it smaller):

L = −log(p_correct)

- `log` here is the natural log (ln), which is `np.log` in NumPy.
- p_correct = the probability the network gave to the right answer.
- Why −log: if p_correct = 1 (fully sure and right), −log(1) = 0, no cost. If p_correct is close to 0 (sure of the wrong answer), −log gets very big. So confident mistakes cost the most.

Then the mean over all examples in the batch is taken:

L = mean( −log(p_correct for each example) )

### Worked example

```python
p = [[0.1, 0.2, 0.7], [0.3, 0.6, 0.1]]
y = [2, 0]   # the correct class for each row
```

Here the probabilities are already given to us. Now we pick out the probability of the correct class in each row.

- Row 0: `y[0]` is 2, so take p[0, 2] = 0.7.
- Row 1: `y[1]` is 0, so take p[1, 0] = 0.3.

In NumPy this is done in one step, without a loop: `p[np.arange(len(y)), y]` gives [0.7, 0.3]. (`np.arange(2)` is [0, 1], the row numbers; `y` gives the column for each row.)

The number of rows of `p` must equal the length of `y` (one label per example).

Now take −ln of each and then the average:

- −ln(0.7) = 0.3567
- −ln(0.3) = 1.2040
- L = (0.3567 + 1.2040) / 2 = 0.780

Why row 1 costs more: the network only gave 0.3 to the right answer there, and was more confident (0.6) in a wrong one.

## Backprop section

This is the section where we tune the network to get better outputs. It is mainly the calculus part: the chain rule from differentiation.

```text
FORWARD ──────────────────────────────────────────────────────────▶

X ──Dense₁──▶ Z₁ ──ReLU──▶ A₁ ──Dense₂──▶ Z₂ ──softmax──▶ P ──loss──▶ L
   (W₁,b₁)                     (W₂,b₂)

◀────────────────────────────────────────────────────────── BACKWARD
   dW₁,db₁    dZ₁        dA₁    dW₂,db₂     dZ₂
```

- During the forward pass we **save** X, Z₁ and A₁, because the backward pass needs them.
- A **gradient** = how much the loss changes if you nudge this number a little. We write it with a `d` in front: `dW2` means "the gradient of the loss with respect to W2".
- Why: if a weight's gradient is positive, making that weight smaller lowers the loss, and vice versa. So the gradient tells each weight which way to move.

We need to adjust the weights and biases so the loss gets as small as possible. Think of standing on a hilly field in fog and always stepping downhill: you end up in a low point (a "minimum"). This is **gradient descent**, and that's why calculus is important here.

### The goal

- We want dL/dW and dL/db for **every** layer (W₁, b₁, W₂, b₂). Those are the numbers we will change.
- We cannot get dL/dW₁ directly, because W₁ is far from the loss. So we go backwards one step at a time: first dL/dZ₂, then dL/dA₁, then dL/dZ₁, and at each Dense layer we pick up its dW and db on the way.
- Multiplying these small steps together is the **chain rule**:

dL/dZ₁ = dL/dZ₂ · dZ₂/dA₁ · dA₁/dZ₁

(We never need dL/dX for training: X is the input data, we don't change it. The "pass the blame backwards" result dX is only needed when there is another layer before it.)

### Chain rule with small numbers

Take a tiny chain: x → a = 2x → b = a + 3 → L = b².

With x = 1:

| step | value | slope of this step |
|------|-------|--------------------|
| a = 2x | 2 | da/dx = 2 |
| b = a + 3 | 5 | db/da = 1 |
| L = b² | 25 | dL/db = 2b = 10 |

dL/dx = 10 · 1 · 2 = 20.

Check: with x = 2 we get a = 4, b = 7, L = 49, and dL/dx = 2·7 · 1 · 2 = 28. Nudging x from 1 to 1.000001 grows L by about 20 × 0.000001, which matches.

Why: each step only knows its own small slope. Multiplying them together gives the slope of the whole chain. Backprop is exactly this, just with matrices.

### The steps to solve the chain rule

**Step 1: Starting at the loss (softmax + cross-entropy together)**

dZ₂ = (P − Y) / n

- `P` = the softmax probabilities, `n` = number of examples in the batch.
- `Y` = the correct answers written as **one-hot** rows: all 0s except a 1 at the correct class. For y = [2, 0] with 3 classes, Y = [ [0, 0, 1], [1, 0, 0] ].
- Example (one example, so n = 1): P = [0.1, 0.2, 0.7], correct class 2, so Y = [0, 0, 1] and dZ₂ = [0.1, 0.2, −0.3].
- Why: the wrong classes get a positive gradient (push their scores down), the right class gets a negative one (push its score up). Dividing by n is because the loss was a mean.
- The softmax and loss slopes combine and simplify to just P − Y, which is why we do them together.

**Step 2: Gradients of Dense₂'s weights and bias**

```python
dW2 = A1.T @ dZ2
db2 = dZ2.sum(axis=0)
```

- `.T` means **transpose**: flip the matrix so rows become columns.
- `sum(axis=0)` adds down each column and squishes it into a 1D array: one number per neuron, the same shape as `b2`.
- Why: each weight's effect on the loss = the input it was multiplied with (from A₁) times the gradient that arrived at its output (from dZ₂), added up over all examples. The bias is added to every example, so its gradient is just dZ₂ added up over the examples.

**Step 3: Pass the blame (gradient) back to A₁**

```python
dA1 = dZ2 @ W2.T
```

- Why: each value in A₁ was sent to every neuron of Dense₂ through the weights W₂, so its blame = the sum of each neuron's gradient times the weight that connects them.

**Step 4: The ReLU gate**

```python
dZ1 = dA1 * (Z1 > 0)
```

- ReLU returns the value as it is if it's positive, else 0. So its slope is 1 where Z₁ > 0 and 0 everywhere else.
- `(Z1 > 0)` is a True/False array that acts like 1s and 0s.
- `*` here is **element-wise** multiplication (each number times the number in the same position), not matrix multiplication (`@`).
- Example: Z₁ = [-1, 2], dA₁ = [0.5, 0.5] → dZ₁ = [0, 0.5].
- Why: a neuron that output 0 didn't affect the loss, so it gets no blame. That's why we saved Z₁ in the forward pass.

**Step 5: Gradients of Dense₁'s weights and bias**

```python
dW1 = X.T @ dZ1
db1 = dZ1.sum(axis=0)
```

Same rule as Step 2, just with X as the input. We don't need dX, because nothing comes before Dense₁.

**Step 6: Update the weights and biases**

```python
W = W - lr * dW
b = b - lr * db
```

- `lr` is the **learning rate**: the size of each step downhill. It is usually kept small (like 0.1 or 0.01), because a big step can jump right over the low point and make the loss go up.
- Example: a weight of 0.5 with gradient 2.0 and lr = 0.1 becomes 0.5 − 0.1 × 2.0 = 0.3.
- Why minus: the gradient points uphill (the way the loss grows), so we step the opposite way.

### Dense layer by hand (to check the rules)

```python
X  = [[1, 2, 3], [0, 1, 0]]       # shape (2, 3)
W  = [[1, 0], [0, 1], [1, -1]]    # shape (3, 2)
dZ = [[0.1, -0.1], [0.2, 0.3]]    # shape (2, 2), the gradient arriving from above
```

| gradient | formula        | result                                   | shape             |
| -------- | -------------- | ---------------------------------------- | ----------------- |
| dW       | X.T @ dZ       | [ [0.1, -0.1], [0.4, 0.1], [0.3, -0.3] ] | (3, 2), same as W |
| db       | dZ.sum(axis=0) | [ 0.3, 0.2 ]                             | (2,), same as b   |
| dX       | dZ @ W.T       | [ [0.1, -0.1, 0.2], [0.2, 0.3, -0.1] ]   | (2, 3), same as X |

Example for one entry: dW[1, 0] = 2·0.1 + 1·0.2 = 0.4 (column 1 of X times column 0 of dZ).

**Shape trick:** every gradient has the same shape as the thing it belongs to. If your dW doesn't have the shape of W, you put the `.T` in the wrong place.

### Checking backprop with nudging (gradient check)

`experiments/backprop_check.py` works out dW two ways:

1. With the backprop formulas above.
2. By nudging each weight up and down by a tiny amount (eps = 0.00001) and measuring how much the loss changes: (L_plus − L_minus) / (2 · eps).

The biggest difference between the two is about 2.5e-11 (0.000000000025), so the formulas are right.

Why: nudging is slow (two loss calculations per weight) but almost impossible to get wrong, so it's a good way to test the fast formulas.
