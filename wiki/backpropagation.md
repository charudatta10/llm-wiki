---
slug: backpropagation
sources:
- backprop_notes.md
tags:
- ml
- deep-learning
- optimization
title: Backpropagation
updated: '2026-04-12T14:42:31.798210+00:00'
---

# Backpropagation

Backpropagation (commonly abbreviated as **backprop**) is the foundational algorithm used to train [[transformers|neural networks]] and other deep learning architectures by efficiently computing the gradient of a scalar loss function with respect to every trainable parameter in the model. It is a systematic application of the **chain rule of calculus** to a [[#computational-graphs|computational graph]], enabling gradient information to flow backward from the output loss through every intermediate operation to each weight. Without backpropagation, training networks of even modest depth would be computationally intractable.

The central insight of backpropagation is that the gradient of the loss with respect to any parameter can be decomposed into a product of *local gradients* along every path from that parameter to the output. This locality means each operation need only know how to compute its own derivative, yet the algorithm correctly assembles global gradient information across arbitrarily deep structures.

---

## The Chain Rule

Backpropagation is, at its mathematical core, a repeated application of the **chain rule of differential calculus**. For a composite function f(g(x)), the chain rule states:

> df/dx = (df/dg) · (dg/dx)

In a neural network with sequential layers L₁, L₂, …, Lₙ and scalar loss J, this generalizes to:

> dJ/dW₁ = (dJ/dLₙ) · (dLₙ/dLₙ₋₁) · … · (dL₂/dL₁) · (dL₁/dW₁)

Each multiplicative term is computed **locally** at its corresponding layer and accumulated via multiplication as gradients propagate backward. In the vector and matrix cases, these local derivatives become **Jacobian matrices**, and the chain rule becomes a sequence of matrix multiplications. For scalar losses (as is typical), the gradient with respect to any weight matrix has the same shape as that matrix, enabling direct parameter updates.

---

## Computational Graphs

A **computational graph** is a directed acyclic graph (DAG) in which:

- **Nodes** represent operations (addition, matrix multiplication, activation functions such as ReLU or softmax, loss computations, etc.).
- **Edges** carry tensors flowing from one operation to the next.

The forward pass of any neural network can be expressed as traversal of such a graph from inputs to outputs. This representation makes the structure of the chain rule explicit: each edge in the backward direction corresponds to one local derivative term.

Modern deep learning frameworks such as **PyTorch** and **JAX** construct computational graphs *dynamically* during the forward pass (a technique called **define-by-run** or **eager execution**). JAX additionally supports functional transformations, expressing backpropagation via its `grad()` transformation. PyTorch exposes it via the `.backward()` method on any scalar tensor. This approach, known as **automatic differentiation (autograd)**, eliminates the need to manually derive or implement gradients for complex architectures such as the [[attention_mechanism|attention mechanism]] or [[transformers|Transformer]] blocks.

---

## Forward and Backward Passes

Training a neural network via backpropagation proceeds in two distinct phases:

### Forward Pass

Inputs flow through the network layer by layer, producing intermediate activations that are **stored in memory** for use during the backward pass. A typical forward pass for a two-layer network might look like:

> x → W₁ → ReLU → W₂ → Softmax → ŷ → CrossEntropyLoss → J

At each step, the output of one operation becomes the input to the next. The final result is the scalar loss J.

### Backward Pass

The gradient of J flows in reverse through the same graph:

1. Initialize the gradient at the output: dJ/dJ = 1.
2. At each node, multiply the **incoming gradient** (from nodes closer to the output) by the **local Jacobian** of that node's operation with respect to its inputs.
3. Pass the resulting gradient backward to all predecessor nodes.

For the two-layer example:

- dJ/dW₂ is computed from dJ/dŷ (the gradient flowing back from the loss) and dŷ/dW₂ (the local Jacobian of the softmax-linear combination with respect to W₂).
- dJ/dW₁ is then computed by further applying the chain rule: dJ/dW₂ · dW₂/dActivation · dActivation/dW₁.

Crucially, intermediate activations stored during the forward pass are reused here, avoiding redundant recomputation. The total computational cost of backpropagation is **O(n)** in the number of parameters — asymptotically identical to the forward pass — making it highly efficient for networks with hundreds of millions of parameters.

---

## Vanishing and Exploding Gradients

A critical numerical challenge arises when gradients are multiplied through many successive layers. Because backpropagation computes a product of local gradients:

- **Vanishing gradients**: If local gradients are consistently less than 1 (as is characteristic of saturating activations like sigmoid or tanh near their extremes), the product shrinks *exponentially* with depth. Parameters in early layers receive near-zero gradient updates, causing those layers to learn extremely slowly or not at all — a fundamental obstacle in training deep networks.
- **Exploding gradients**: If local gradients are consistently greater than 1, the product grows *exponentially*, leading to numerically unstable updates and divergent training.

### Mitigations

Several techniques have been developed to address these instabilities:

| Technique | Mechanism |
|---|---|
| **ReLU activations** | Gradient equals 1 for positive inputs, avoiding saturation-induced vanishing. |
| **Gradient clipping** | Caps the norm of the gradient vector to a fixed threshold before the weight update, preventing explosions. |
| **Xavier / He initialization** | Carefully scales initial weights so that activation and gradient variances are preserved across layers at initialization. |
| **Residual (skip) connections** | Allow gradients to bypass stacked layers via additive shortcuts, creating a direct path for gradient flow to earlier layers. Widely used in [[transformers|Transformer]] architectures. |
| **Batch normalization** | Normalizes layer inputs during training, stabilizing activation magnitudes and reducing the sensitivity of gradient magnitudes to parameter scale. |

---

## Weight Update

Backpropagation computes gradients; an **optimizer** uses those gradients to update parameters. Given the gradient ∇W for parameter W, common update rules include:

**Stochastic Gradient Descent (SGD):**

> W ← W − lr · ∇W

**Adam (Adaptive Moment Estimation):**

> W ← W − lr · m̂ / (√v̂ + ε)

where:
- lr is the learning rate,
- m̂ is the bias-corrected **first moment** (exponential moving average of gradients),
- v̂ is the bias-corrected **second moment** (exponential moving average of squared gradients),
- ε is a small constant for numerical stability.

Adam and its variants adapt the effective learning rate per parameter based on historical gradient statistics, making them particularly effective for training large models such as [[transformers|Transformers]].

---

## Relationship to Deep Learning

Backpropagation is what makes arbitrarily deep neural networks trainable in practice. Its O(n) cost relative to the number of parameters — equivalent to a single forward pass — means that adding more layers does not exponentially increase the cost of gradient computation. This property, combined with GPU-accelerated tensor operations and automatic differentiation libraries, has enabled the scaling of models from thousands to hundreds of billions of parameters.

Architectures such as the [[transformers|Transformer]], which underlies modern large language models, rely entirely on backpropagation for training. The [[attention_mechanism|attention mechanism]] within Transformers involves complex, non-local interactions between sequence positions, yet backprop through the attention computation is handled automatically by autograd systems, producing correct gradients without manual derivation. The [[applications|practical applications]] of deep learning — image recognition, natural language processing, speech synthesis, and beyond — are made possible by the scalable, efficient gradient computation that backpropagation provides.

---

## See Also

- [[transformers|Transformers]]
- [[attention_mechanism|Attention Mechanism]]
- [[applications|Applications]]