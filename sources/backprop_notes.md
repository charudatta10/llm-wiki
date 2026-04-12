# Notes on Backpropagation

## What is Backpropagation?

Backpropagation (backprop) is the algorithm used to train neural networks by computing
the gradient of the loss function with respect to every weight in the network. It is an
efficient application of the chain rule of calculus to a computational graph.

The key insight: the gradient of the loss with respect to any parameter can be decomposed
into a product of local gradients along the path from that parameter to the output.

## The Chain Rule

Given a composite function f(g(x)), the chain rule states:
  df/dx = (df/dg) * (dg/dx)

In a neural network with layers L1, L2, ..., Ln and loss J:
  dJ/dW1 = (dJ/dLn) * (dLn/dLn-1) * ... * (dL2/dL1) * (dL1/dW1)

Each term is computed locally at each layer and multiplied together.

## Computational Graphs

A computational graph represents the forward pass of a network as a directed acyclic
graph (DAG). Each node is an operation (add, multiply, activation function). Edges
carry the data (tensors) flowing forward.

During backpropagation:
1. Perform a forward pass, storing intermediate activations.
2. Compute the loss at the output.
3. Propagate gradients backward through the graph using the chain rule.
4. At each node, multiply the incoming gradient by the local Jacobian.

## Forward and Backward Passes

**Forward pass**: inputs flow through the network, producing predictions.
  x → W1 → relu → W2 → softmax → ŷ → CrossEntropyLoss → J

**Backward pass**: gradient of J flows backward:
  dJ/dW2 computed from dJ/dŷ and dŷ/dW2
  dJ/dW1 computed from dJ/dW2 and dW2/dW1 (chain rule)

## Vanishing and Exploding Gradients

When gradients are multiplied through many layers:
- **Vanishing gradients**: if local gradients < 1, product shrinks exponentially → early layers receive tiny updates → network learns slowly or not at all.
- **Exploding gradients**: if local gradients > 1, product grows exponentially → training becomes unstable.

Mitigations:
- Use ReLU activations (gradient = 1 for positive inputs).
- Gradient clipping (cap gradient norm to a threshold).
- Careful weight initialization (Xavier, He initialization).
- Residual connections (skip connections allow gradients to bypass layers).
- Batch normalization (stabilizes activations and gradient magnitudes).

## Weight Update

After backprop computes the gradient ∇W for each weight W, an optimizer uses it to
update the weights:

  SGD:    W ← W - lr * ∇W
  Adam:   W ← W - lr * m̂ / (√v̂ + ε)   (adaptive per-parameter learning rate)

where lr is the learning rate, m̂ is the bias-corrected first moment (mean), and
v̂ is the bias-corrected second moment (variance) of the gradient.

## Relationship to Neural Networks

Backpropagation is what makes deep neural networks trainable. Without it, computing
gradients through 100+ layer networks would be computationally infeasible. Backprop
is O(n) in the number of parameters — the same cost as the forward pass.

Modern deep learning frameworks (PyTorch, JAX) implement backprop via automatic
differentiation (autograd), which builds the computational graph dynamically during
the forward pass and runs backprop on demand via .backward() or grad().
