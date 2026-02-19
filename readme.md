# Convolutional Neural Networks — Implementation (SIGNS Dataset)

This document explains the full Convolutional Neural Network (CNN) pipeline implemented in **TensorFlow 2.x (Eager Execution)** for the SIGNS dataset.

This implementation uses:

- `tf.Variable`
- `tf.nn.conv2d`
- `tf.GradientTape`
- `tf.keras.optimizers.Adam`

---

# 🎯 Problem Overview

We solve a **multi-class image classification** problem.

### Dataset: SIGNS

- Hand gesture images (digits 0–5)
- 6 total classes
- Image size: **64 × 64 × 3**
- RGB images

### Dataset Shapes (After Preprocessing)

\[
X\_{train} \in \mathbb{R}^{1080 \times 64 \times 64 \times 3}
\]

\[
Y\_{train} \in \mathbb{R}^{1080 \times 6}
\]

\[
X\_{test} \in \mathbb{R}^{120 \times 64 \times 64 \times 3}
\]

\[
Y\_{test} \in \mathbb{R}^{120 \times 6}
\]

### Preprocessing Steps

1. Normalize images:

\[
X = \frac{X}{255}
\]

2. One-hot encode labels:

\[
Y \in \{0,1\}^{6}
\]

---

# 🧠 CNN Architecture (TF2 Version)

\[
\textbf{CONV2D} \rightarrow \textbf{ReLU} \rightarrow \textbf{MAXPOOL}
\]

\[
\rightarrow
\]

\[
\textbf{CONV2D} \rightarrow \textbf{ReLU} \rightarrow \textbf{MAXPOOL}
\]

\[
\rightarrow
\]

\[
\textbf{FLATTEN} \rightarrow \textbf{FULLY CONNECTED (6 logits)}
\]

---

# 🔍 Layer-by-Layer Mathematical Understanding

---

## 1️⃣ Convolution Layer

Convolution operation:

\[
Z = W \* X
\]

Where:

- \(W\) = filter tensor
- \(X\) = input image batch
- Output depth = number of filters

### Filter Shapes Used

\[
W1 = [4,4,3,8]
\]

\[
W2 = [2,2,8,16]
\]

---

## 2️⃣ ReLU Activation

\[
ReLU(x) = \max(0,x)
\]

- Introduces non-linearity
- Prevents vanishing gradients
- Sparse activation

---

## 3️⃣ Max Pooling

Reduces spatial dimensions.

Used:

- First pooling: 8×8 window, stride 8
- Second pooling: 4×4 window, stride 4

Benefits:

- Reduces computation
- Improves translation invariance
- Extracts dominant features

---

## 4️⃣ Flatten Layer

Transforms:

\[
(m,h,w,c) \rightarrow (m, h \cdot w \cdot c)
\]

Required before dense layer.

---

## 5️⃣ Fully Connected Layer

Linear transformation:

\[
Z^{[3]} = W^{[3]}F + b^{[3]}
\]

Output:

\[
(m,6)
\]

⚠️ These are **logits**, not probabilities.

---

# 📉 Cost Function (Softmax Cross Entropy)

Softmax:

\[
\hat{y}\_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
\]

Cross entropy:

\[
Loss = -\sum y_i \log(\hat{y}\_i)
\]

Final cost:

\[
J = \frac{1}{m}\sum Loss^{(i)}
\]

TensorFlow 2 implementation:

`tf.nn.softmax_cross_entropy_with_logits`

Important:

- Pass raw logits
- Labels must be one-hot encoded

---

# ⚙️ Optimization — Adam

We use:

`tf.keras.optimizers.Adam`

Update rule:

\[
\theta = \theta - \alpha \frac{m_t}{\sqrt{v_t} + \epsilon}
\]

Advantages:

- Adaptive learning rate
- Combines Momentum + RMSProp
- Fast convergence

---

# 🔁 Training Flow in TensorFlow 2

TensorFlow 2 uses **Eager Execution**.

No sessions.
No placeholders.
No feed_dict.

Instead:

with tf.GradientTape() as tape:
logits = forward_propagation(X_batch, parameters)
loss = compute_cost(logits, Y_batch)

gradients = tape.gradient(loss, trainable_variables)
optimizer.apply_gradients(zip(gradients, trainable_variables))

This makes TF2 behave more like PyTorch.

---

# 🧮 Mini-Batch Training Procedure

For each epoch:

1. Shuffle training data
2. Split into mini-batches
3. For each mini-batch:
   - Forward pass
   - Compute loss
   - Compute gradients (automatic differentiation)
   - Update parameters
4. Track cost
5. Repeat

---

# 📊 Accuracy Computation

Predictions:

\[
\hat{y} = argmax(Z, axis=1)
\]

True labels:

\[
y = argmax(Y, axis=1)
\]

Accuracy:

\[
Accuracy = \frac{1}{m}\sum 1(\hat{y} = y)
\]

---

# 🚀 Expected Results

After training (~100 epochs):

- Train Accuracy ≈ 94%
- Test Accuracy ≈ 78%

Observation:

Train accuracy > Test accuracy → mild overfitting

---

# 📈 How to Improve Performance

- Add Dropout
- Add L2 Regularization
- Reduce learning rate
- Increase epochs
- Data augmentation
- Convert to full `tf.keras.Model` subclass

---

# 🧠 Deep Understanding Checklist

You should now understand:

- Why CNNs are better than fully connected layers for images
- How filter size affects receptive field
- Why padding preserves spatial dimensions
- Why logits (not softmax output) are used in cost
- How automatic differentiation works in TF2
- Why Adam converges faster than vanilla GD
- Difference between TF1 graph execution and TF2 eager execution

---

# 🔄 TF1 vs TF2 Comparison (Conceptual)

| TF1             | TF2                     |
| --------------- | ----------------------- |
| Session-based   | Eager execution         |
| Placeholder     | Direct tensor input     |
| feed_dict       | Direct Python execution |
| tf.contrib      | Removed                 |
| Graph execution | Dynamic execution       |

TF2 is more intuitive and production-ready.

---

# 🏁 Final Perspective

This implementation demonstrates:

- Manual CNN construction in TensorFlow 2
- Custom training loop with GradientTape
- Multi-class classification pipeline
- End-to-end deep learning workflow

This README serves as a **long-term revision reference** for:

- CNN mathematics
- TensorFlow 2 training mechanics
- Mini-batch optimization
- Image classification systems

---
