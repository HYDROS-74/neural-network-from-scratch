# Neural Network from Scratch (NumPy only) — Project Plan

**Goal:** Build a small neural network using **only NumPy** (no PyTorch, TensorFlow or Keras) and train it to recognise handwritten digits (MNIST) with **≥ 95% test accuracy**. Along the way, learn Git from zero and publish the project on GitHub.

**What you already know:** Python, OOP, basic NumPy and pandas.
**What you will learn:** vectorised NumPy, the maths behind deep learning (forward pass, backpropagation, gradient descent), testing with `pytest`, and Git/GitHub end to end.

> **Rule for this project:** don't copy-paste a finished network from the internet. Read the maths, write the code yourself, and check it with the "Verify" step under each task. Getting stuck is part of learning this.

---

## How to use this plan

- Work through the phases **in order**. Each phase ends with a **✅ Checkpoint**: don't move on until it passes.
- Each task has **Do** (what to build), **Verify** (how you know it works) and **Git** (what to practise).
- Tick the boxes `[ ]` → `[x]` as you go. Committing this file with the ticks is good Git practice too.
- Estimated total time: **3–5 weeks** at a few hours per week.

---

## Final folder structure (what you're building towards)

```
neural_network_project/
├── .gitignore
├── README.md
├── plan.md                 ← this file
├── requirements.txt
├── nn/                     ← your library (a Python package)
│   ├── __init__.py
│   ├── layers.py           ← Dense layer
│   ├── activations.py      ← ReLU, Softmax
│   ├── losses.py           ← Cross-entropy
│   └── network.py          ← Network class (holds layers, trains, predicts)
├── data/                   ← MNIST lives here (NOT committed to Git)
├── train_xor.py            ← tiny sanity-check problem
├── train_mnist.py          ← the real thing
├── tests/
│   └── test_gradients.py
└── images/                 ← plots for the README (loss curve, predictions)
```

Don't create all of this now. You'll build it up one phase at a time.

---

# Phase 0 — Setup and your first Git commits

## 0.1 Understand what Git is (15 minutes of reading, no code)

Git is a **save-point system for your code**. The words you need:

| Word | Meaning |
|---|---|
| **repository (repo)** | A project folder that Git tracks. The hidden `.git/` folder inside is where Git stores the history. |
| **working directory** | Your files as they are right now. |
| **staging area** | A "shopping basket" of changes you've picked for the next save point. |
| **commit** | A save point: a snapshot of the staged changes, with a message. |
| **branch** | A separate line of work. `main` is the default. |
| **remote** | A copy of the repo somewhere else, e.g. GitHub. Usually called `origin`. |
| **push / pull** | Send your commits to the remote / fetch new commits from it. |

The basic loop you'll repeat hundreds of times:

```
edit files  →  git add (stage)  →  git commit (save)  →  git push (upload)
```

## 0.2 Check your Git setup

Your folder already has a `.git/` (someone ran `git init` here), but it has **no commits yet**. Open the folder in VS Code (`File → Open Folder → neural_network_project`), then open the terminal with **Ctrl + `**.

```bash
git --version                 # should print git version 2.x
git config --global user.name   # should print your name
git config --global user.email  # should print the email you use on GitHub
git status                    # "On branch master/main, No commits yet"
```

Make sure your default branch is called `main` (GitHub's default):

```bash
git config --global init.defaultBranch main
git branch -m main            # renames the current branch to main
```

- [ ] `git status` says `On branch main` and `No commits yet`.

> **If you ever want to start a repo from scratch:** `cd` into the folder and run `git init`. That's all `git init` does: it creates the `.git/` folder.

## 0.3 Create a virtual environment for this project

A virtual environment (venv) keeps this project's packages separate from everything else.

```bash
python3 -m venv .venv
source .venv/bin/activate          # your prompt now starts with (.venv)
pip install numpy matplotlib pytest scikit-learn
pip freeze > requirements.txt
```

> `scikit-learn` is used **only to download MNIST**. You're not allowed to use it for the network itself.

In VS Code: **Ctrl+Shift+P → "Python: Select Interpreter" →** pick `./.venv/bin/python`.

- [ ] `python -c "import numpy; print(numpy.__version__)"` works inside the venv.

## 0.4 Create `.gitignore` (before your first commit!)

`.gitignore` lists files Git should **never** track. Create a file called `.gitignore` with:

```
# virtual environment
.venv/

# python cache
__pycache__/
*.pyc

# dataset and saved models (too big for Git)
data/
*.npz

# editor / OS junk
.vscode/
.DS_Store
.ipynb_checkpoints/
```

**Verify:** run `git status`. You should **not** see `.venv/` listed. If you do, check the spelling in `.gitignore`.

## 0.5 Write a starter README

Create `README.md`:

```markdown
# Neural Network from Scratch

A neural network built using only NumPy, trained on MNIST handwritten digits.

🚧 Work in progress.
```

## 0.6 Your first commit 🎉

```bash
git status                     # see untracked files (red)
git add .gitignore README.md requirements.txt plan.md
git status                     # now they're staged (green)
git commit -m "Initial commit: project setup, README, plan"
git log                        # see your commit (press q to quit)
git log --oneline              # compact version
```

**The same thing in VS Code:** click the **Source Control** icon in the left bar (or press **Ctrl+Shift+G**). Click **+** next to a file to stage it, type a message in the box, then click **✓ Commit**. Try it both ways during this project. Know the commands first, then use the buttons once you understand what they do.

**How to write good commit messages:**
- Use the imperative mood, like a command: "Add dense layer", not "added dense layer" or "stuff".
- Keep the first line under about 60 characters.
- One commit = one logical change.

## 0.7 Put it on GitHub

1. Go to github.com → **New repository** → name it `neural-network-from-scratch`. **Don't** tick "Add README" (you already have one). Click Create.
2. GitHub needs proof it's you. The easiest way is the GitHub CLI:
   ```bash
   sudo apt install gh
   gh auth login        # choose GitHub.com → HTTPS → login with browser
   ```
   (The alternative is an SSH key. Look up "GitHub SSH key setup" if you prefer that.)
3. Connect your local repo to GitHub and push:
   ```bash
   git remote add origin https://github.com/<your-username>/neural-network-from-scratch.git
   git remote -v                  # shows the remote you just added
   git push -u origin main        # -u means "remember this", so next time just: git push
   ```
4. Refresh the GitHub page. Your files are there.

### ✅ Checkpoint 0
- [ ] Repo is on GitHub with README, plan.md, .gitignore, requirements.txt
- [ ] `.venv/` is **not** on GitHub
- [ ] You can explain the difference between `git add`, `git commit` and `git push`

---

# Phase 1 — The maths, on paper first (no code)

You can't debug what you don't understand. Spend one or two sessions here.

**Watch / read:**
- 3Blue1Brown, *Neural Networks* series on YouTube (chapters 1–4). This is essential.
- Optional: Michael Nielsen, *Neural Networks and Deep Learning*, chapters 1–2 (free online).

**On paper, make sure you can write down:**

1. **Dense layer forward:** `Z = X @ W + b`
   - `X` shape `(batch, n_in)`, `W` shape `(n_in, n_out)`, `b` shape `(1, n_out)`, `Z` shape `(batch, n_out)`
2. **ReLU:** `relu(z) = max(0, z)`. Its derivative is `1 if z > 0 else 0`.
3. **Softmax:** `softmax(z)_i = exp(z_i) / Σ_j exp(z_j)`. It turns scores into probabilities.
4. **Cross-entropy loss:** `L = -mean( log(p_correct_class) )`
5. **The key backprop result:** for softmax + cross-entropy together, the gradient w.r.t. the scores is simply
   `dZ = (probs - one_hot_labels) / batch_size`
6. **Dense layer backward**, given `dZ` (gradient flowing in from above):
   - `dW = X.T @ dZ`
   - `db = sum(dZ, axis=0)`
   - `dX = dZ @ W.T`  ← this gets passed to the previous layer
7. **Gradient descent update:** `W = W - learning_rate * dW`

**Shape sanity rule:** a gradient always has the **same shape** as the thing it's the gradient of (`dW.shape == W.shape`). You'll use this rule a lot when debugging.

- [ ] Write the 7 formulas above in your own notes (Obsidian works) and check the shapes line up for a batch of 4 inputs, 3 features, 2 outputs.

### ✅ Checkpoint 1
- [ ] You can explain *in words* what backpropagation does: it uses the chain rule to work out how much each weight contributed to the error.

---

# Phase 2 — Building blocks (`nn/` package)

From here on you'll practise **branches**. A branch lets you work on a feature without touching `main` until it works.

## Git skill for this phase: branches and merging

```bash
git switch -c feature/dense-layer   # create + switch to a new branch
# ... write code, commit as you go ...
git switch main                     # go back to main
git merge feature/dense-layer       # bring the work into main
git branch -d feature/dense-layer   # delete the branch (its work is in main now)
git push
```

VS Code shows the current branch in the **bottom-left corner**. Click it to switch or create branches.

## 2.1 Package skeleton

**Do:** create `nn/__init__.py` (it can be empty) and empty files `layers.py`, `activations.py`, `losses.py`, `network.py`.
**Git:** `git switch -c feature/building-blocks`, then commit: `"Add nn package skeleton"`.

## 2.2 Dense layer — `nn/layers.py`

**Do:** write a class `Dense` with:
- `__init__(self, n_in, n_out)`: initialise `self.W` with **He initialisation**: `np.random.randn(n_in, n_out) * np.sqrt(2 / n_in)`. Initialise `self.b = np.zeros((1, n_out))`.
- `forward(self, X)`: **save `X`** on `self` (backward needs it), return `X @ W + b`.
- `backward(self, dZ)`: compute and **store** `self.dW` and `self.db`, then **return** `dX`.

**Verify** in a scratch script or the Python REPL:
```python
layer = Dense(3, 2)
out = layer.forward(np.ones((4, 3)))
print(out.shape)              # (4, 2)
dX = layer.backward(np.ones((4, 2)))
print(dX.shape, layer.dW.shape, layer.db.shape)   # (4, 3) (3, 2) (1, 2)
```
**Git:** commit `"Add Dense layer with forward and backward"`.

## 2.3 Activations — `nn/activations.py`

**Do:** write class `ReLU` with `forward(Z)` (save `Z`, return `np.maximum(0, Z)`) and `backward(dA)` (return `dA * (Z > 0)`).

**Do:** write the function `softmax(Z)`. ⚠️ **Numerical stability trick:** subtract the row max first: `Z - Z.max(axis=1, keepdims=True)`. Otherwise `exp(1000)` overflows to `inf`.

**Verify:**
```python
p = softmax(np.array([[1.0, 2.0, 3.0], [1000, 1000, 1000]]))
print(p.sum(axis=1))          # [1. 1.]  — no nan!
```
**Git:** commit `"Add ReLU and numerically stable softmax"`.

## 2.4 Loss — `nn/losses.py`

**Do:** write class `SoftmaxCrossEntropy`:
- `forward(Z, y)` where `y` holds integer labels (e.g. `[3, 0, 7]`): compute `probs = softmax(Z)`, save it, and return the mean of `-log(probs[range(batch), y])`. Add a tiny `1e-12` inside the log so it never computes `log(0)`.
- `backward()`: return `(probs - one_hot(y)) / batch_size`.

**Verify:** with random scores over 10 classes, the loss should be about **`-log(1/10) ≈ 2.30`**. Remember this number. It's the loss of a network that is guessing randomly.

**Git:** commit, then merge into main:
```bash
git switch main
git merge feature/building-blocks
git log --oneline --graph         # see the branch history
git push
```

## 2.5 ⭐ Gradient check (the most important test in this project)

Backprop bugs are **silent**: the code runs, but the network just doesn't learn. A gradient check compares your backprop gradient against a slow numerical estimate:

```
numerical_grad ≈ (L(w + ε) - L(w - ε)) / (2ε)      with ε = 1e-5
```

**Do:** create `tests/test_gradients.py` with a pytest test that:
1. Builds a tiny network: Dense(4→5) → ReLU → Dense(5→3) → SoftmaxCrossEntropy, on random data of batch size 6.
2. Runs forward + backward to get your analytic `dW`.
3. For each entry of `W`, nudges it by ±ε, recomputes the loss, and builds the numerical gradient.
4. Asserts the relative error is tiny: `np.allclose(analytic, numerical, atol=1e-6)` or relative error `< 1e-5`.

**Verify:** `pytest -v` → passes. **Then break your backward on purpose** (e.g. remove `.T` from `dX`) and confirm the test **fails**. A test that can't fail is useless.

**Git skill:** undo that deliberate break with Git instead of retyping:
```bash
git diff                          # shows exactly what you changed (red = removed, green = added)
git restore nn/layers.py          # throws away uncommitted changes to that file
```

**Git:** commit `"Add gradient check test"` and push.

### ✅ Checkpoint 2
- [ ] `pytest -v` passes
- [ ] You've used `git switch -c`, `git merge`, `git diff` and `git restore`

---

# Phase 3 — The Network class and a sanity check on XOR

## 3.1 `nn/network.py`

**Do:** write class `Network`:
- `__init__(self, layers, loss)`: takes a list like `[Dense(2, 8), ReLU(), Dense(8, 2)]` and a loss object.
- `forward(X)`: pass `X` through each layer in order.
- `backward()`: start from `loss.backward()`, pass the gradient through layers in **reverse** order.
- `step(lr)`: for every layer that has `W`, do `W -= lr * dW` and `b -= lr * db`.
- `predict(X)`: `forward(X).argmax(axis=1)`.

Keep it simple. No optimiser classes or callbacks yet.

## 3.2 `train_xor.py` — the sanity check

XOR is the classic "a straight line can't solve this" problem:

| x1 | x2 | label |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

**Do:** train `[Dense(2, 8), ReLU(), Dense(8, 2)]` for 2000 steps with `lr = 0.1`, printing the loss every 200 steps.

**Verify:**
- [ ] Loss starts around **0.69** (that's `-log(1/2)`, random guessing for 2 classes) and goes down towards **~0.0**.
- [ ] `predict` returns `[0, 1, 1, 0]`.

> 💡 **Debugging tip (the "overfit a tiny dataset" rule):** if your network can't get perfect accuracy on 4 data points, something is broken. Fix it **here**, not on MNIST.

**Git:** commit `"Add Network class and XOR sanity check"`, push.

### ✅ Checkpoint 3
- [ ] XOR solved 100%

---

# Phase 4 — MNIST

## Git skill for this phase: GitHub Issues + Pull Requests

Real teams don't merge on their own laptops. They open a **Pull Request (PR)** on GitHub. Practise this even though you're working alone:

1. On GitHub → **Issues → New issue**: "Train network on MNIST". Note its number (e.g. `#1`).
2. Locally: `git switch -c feature/mnist`, do the work, commit.
3. `git push -u origin feature/mnist`
4. On GitHub, a yellow banner appears → **Compare & pull request**. In the description write `Closes #1`.
5. Read your own diff on the PR page (it's a good habit), then click **Merge pull request**.
6. Back locally:
   ```bash
   git switch main
   git pull                     # download the merge you just did on GitHub
   git branch -d feature/mnist
   ```
   Issue #1 closes automatically.

## 4.1 Load the data

**Do:** in `train_mnist.py`, write a `load_mnist()` function:
```python
from sklearn.datasets import fetch_openml
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
```
- Convert: `X = X.astype(np.float32) / 255.0` (scales pixels to 0–1) and `y = y.astype(int)`.
- Split: first 60,000 rows = train, last 10,000 = test.
- **Cache it:** save to `data/mnist.npz` with `np.savez_compressed`, and next time load from that file. The download is slow, so only do it once.

**Verify:** shapes are `(60000, 784)` / `(10000, 784)`, and `X.min(), X.max()` is `0.0, 1.0`. Plot one image: `plt.imshow(X[0].reshape(28, 28), cmap="gray")`, with its label as the title.

**Verify:** `git status` must **not** show `data/` (your `.gitignore` is doing its job).

## 4.2 Mini-batch training loop

**Do:** network `[Dense(784, 128), ReLU(), Dense(128, 10)]`.
For each **epoch** (one pass over all training data):
1. Shuffle the training data: `idx = np.random.permutation(60000)`.
2. Loop over batches of 64: forward → loss → backward → step.
3. At the end of the epoch, print the **average training loss** and the **test accuracy**.

Start with `lr = 0.1` and 10 epochs.

**Verify:**
- [ ] Loss at the very first batch ≈ **2.30** (random guessing over 10 classes)
- [ ] Test accuracy after epoch 1: > 90%
- [ ] Test accuracy after 10 epochs: **≥ 95%** (97%+ is possible)

**If it doesn't learn:**
- Loss stuck at 2.30 → `lr` too small, or gradients not reaching the layers (check `step`).
- Loss becomes `nan` → `lr` too big, or softmax isn't using the max-subtraction trick.
- Gradient check still passes? Then the bug is in the training loop, not in backprop.

## 4.3 Save and load the trained model

**Do:** add `save(path)` / `load(path)` to `Network` using `np.savez` (store each layer's W and b). Save to `data/model.npz` (ignored by Git).

**Verify:** load the saved model in a fresh run and get the same test accuracy without retraining.

**Git:** commit, push the branch, open the PR, merge it on GitHub, `git pull`.

### ✅ Checkpoint 4
- [ ] ≥ 95% test accuracy
- [ ] You've merged your first Pull Request

---

# Phase 5 — Results, plots and the README

A GitHub project is judged in about 30 seconds on its README. Make it good.

## 5.1 Plots (save into `images/`)

- [ ] **Loss curve:** training loss per epoch → `images/loss_curve.png`
- [ ] **Sample predictions:** a 4×4 grid of test images with "pred / true" as titles → `images/predictions.png`
- [ ] **Mistakes:** a grid of misclassified images. Which digits confuse your network?
- [ ] **Confusion matrix** (10×10, build it yourself with NumPy, show it with `plt.imshow`)

## 5.2 README

Rewrite `README.md` with:
1. **Title + one-sentence description**
2. **Results:** final accuracy + the loss curve and predictions images (`![loss](images/loss_curve.png)`)
3. **How it works:** a short explanation of forward pass, backprop and gradient descent, with the key formulas from Phase 1
4. **How to run:**
   ```bash
   git clone https://github.com/<you>/neural-network-from-scratch.git
   cd neural-network-from-scratch
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   python train_mnist.py
   pytest
   ```
5. **What I learned:** 3–5 bullet points in your own words

**Verify:** open the repo on GitHub and check that the images actually show up.

## 5.3 Git skill: tags and releases

A tag marks a specific commit as a version:

```bash
git tag -a v1.0 -m "First working version: 97% on MNIST"
git push origin v1.0
```
On GitHub → **Releases → Draft a new release** → choose `v1.0` → write a short changelog.

### ✅ Checkpoint 5
- [ ] README has results, images and run instructions
- [ ] `v1.0` release exists on GitHub

---

# Phase 6 — Automate tests with GitHub Actions

GitHub can run `pytest` automatically on every push (this is called **CI**, continuous integration).

**Do:** create `.github/workflows/tests.yml`:
```yaml
name: tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install numpy pytest
      - run: pytest -v
```

**Verify:** push it, open the **Actions** tab on GitHub, and you should see a green ✅. Break a test on a branch, push, and watch it go red ❌ on the PR. Then fix it.

**Bonus:** add the badge to your README (Actions tab → your workflow → "..." → Create status badge).

### ✅ Checkpoint 6
- [ ] Green CI badge on your README

---

# Phase 7 — Stretch goals (pick any, one branch each)

Each of these is one `feature/...` branch → PR → merge:

- [ ] **Momentum or Adam optimiser.** Compare loss curves against plain SGD on one plot.
- [ ] **Second hidden layer** (784→256→128→10). Does accuracy improve?
- [ ] **Learning-rate experiments:** train with `lr` = 0.01, 0.1, 0.5 and plot all three loss curves.
- [ ] **Dropout** (regularisation).
- [ ] **Draw your own digit:** draw a digit in any paint app, resize it to 28×28, invert colours if needed, and feed it to `predict`.
- [ ] **Validation split:** hold out 5,000 training images for tuning so the test set stays untouched.

---

# Git cheat sheet (keep this open)

| Command | What it does |
|---|---|
| `git status` | What changed? What's staged? **Run this constantly.** |
| `git add <file>` / `git add .` | Stage one file / everything |
| `git commit -m "msg"` | Save a snapshot |
| `git log --oneline --graph` | View history |
| `git diff` | See unstaged changes |
| `git diff --staged` | See staged changes |
| `git restore <file>` | Discard uncommitted changes to a file ⚠️ |
| `git restore --staged <file>` | Unstage (keep the changes) |
| `git commit --amend` | Fix the **last** commit's message or contents (only before pushing!) |
| `git switch -c <branch>` | Create + switch to a branch |
| `git switch <branch>` | Switch branch |
| `git merge <branch>` | Merge a branch into the current one |
| `git branch` / `git branch -d <b>` | List / delete branches |
| `git push` / `git pull` | Upload / download commits |
| `git stash` / `git stash pop` | Temporarily shelve changes / bring them back |
| `git tag -a v1.0 -m "msg"` | Mark a version |

**Golden rules**
1. `git status` before and after everything.
2. Commit small and often: each commit should do one thing.
3. Never commit `.venv/`, data files or passwords.
4. Never `git push --force` on `main`.
5. If you're scared you'll break something, make a branch first. Branches are free.

---

# Progress tracker

- [ ] Phase 0 — Setup and first commits
- [ ] Phase 1 — Maths on paper
- [ ] Phase 2 — Building blocks + gradient check
- [ ] Phase 3 — Network class + XOR
- [ ] Phase 4 — MNIST ≥ 95%
- [ ] Phase 5 — Plots, README, v1.0 release
- [ ] Phase 6 — GitHub Actions CI
- [ ] Phase 7 — Stretch goals
