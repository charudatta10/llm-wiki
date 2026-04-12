---
slug: neural_networks
sources:
- attention_paper_excerpt.txt
- backprop_notes.md
tags:
- ml
- deep-learning
title: Neural Networks
updated: '2026-04-12T14:43:02.792335+00:00'
---

# Neural Networks

Artificial neural networks (ANNs) are computational models loosely inspired by the structure of biological neural systems. They are composed of interconnected units (neurons or nodes) organized into layers, capable of learning complex mappings from data through iterative parameter adjustment. Neural networks form the foundation of modern deep learning and underpin advances in natural language processing, computer vision, speech recognition, and many other domains.

## Fundamental Concepts

A neural network consists of an input layer, one or more hidden layers, and an output layer. Each neuron computes a weighted sum of its inputs, applies a nonlinear activation function, and passes the result to subsequent layers. The capacity of a network to approximate arbitrary functions increases with depth (number of layers) and width (number of neurons per layer). Parameters — weights and biases — are learned via [[backpropagation]] combined with gradient-based optimization algorithms such as stochastic gradient descent (SGD), Adam, or RMSProp.

Key components include:

- **Weights and biases**: Learnable scalar parameters governing the strength of connections between neurons.
- **Activation functions**: Nonlinear transformations (e.g., ReLU, sigmoid, tanh, softmax) that enable networks to model complex, non-linear relationships.
- **Loss functions**: Scalar objectives (e.g., cross-entropy, mean squared error) that quantify prediction error and are minimized during training.
- **Layers**: Structural units grouping neurons with shared functional roles (dense/fully connected, convolutional, recurrent, attention-based, etc.).

## Core Architectures

### Feedforward Networks

The simplest class of neural network, in which information flows strictly from input to output without cycles. Also called multilayer perceptrons (MLPs), these networks apply successive linear transformations interleaved with nonlinearities. They are universal function approximators in theory, though practical performance depends heavily on depth, width, regularization, and training data.

### Convolutional Neural Networks (CNNs)

CNNs exploit spatial locality and translational invariance through convolutional filters that share parameters across positions. They are particularly effective for grid-structured data such as images. Core operations include convolution, pooling (max or average), and fully connected classification heads. Architectures such as LeNet, AlexNet, VGG, ResNet, and EfficientNet have progressively advanced image recognition benchmarks.

### Recurrent Neural Networks (RNNs)

RNNs process sequential data by maintaining a hidden state updated at each time step, allowing the network to capture temporal dependencies. Variants include Long Short-Term Memory (LSTM) networks and Gated Recurrent Units (GRUs), which address the vanishing gradient problem through gating mechanisms. RNNs process sequences with O(n) sequential operations and have path lengths between distant positions of O(n), which can hinder learning of long-range dependencies.

### Transformer Networks

The Transformer, introduced by Vaswani et al. (2017) in "Attention Is All You Need," represents a major architectural departure from recurrent and convolutional models. It is based entirely on [[attention_mechanism|attention mechanisms]], dispensing with recurrence and convolution. The Transformer has become the dominant architecture for sequence transduction tasks and forms the basis of large language models. See [[transformers]] for extended treatment.

The Transformer employs an **encoder-decoder structure**, each side consisting of a stack of N = 6 identical layers.

**Encoder layers** contain two sub-layers:
1. A multi-head self-attention mechanism
2. A position-wise feed-forward network (FFN)

Each sub-layer is wrapped with a residual connection and layer normalization, yielding outputs of the form `LayerNorm(x + Sublayer(x))`.

**Decoder layers** contain three sub-layers:
1. A masked multi-head self-attention mechanism (preventing attention to future positions, ensuring position *i* attends only to positions ≤ *i*)
2. A multi-head cross-attention over the encoder output
3. A position-wise feed-forward network

Each sub-layer in the decoder is likewise wrapped with residual connections and layer normalization.

## Attention Mechanisms

Attention is a mechanism by which a neural network dynamically weights different parts of its input when producing an output, allowing selective focus on relevant information. Attention functions map a query and a set of key-value pairs to an output, computed as a weighted sum of the values, where weights derive from a compatibility function between the query and each key. See [[attention_mechanism]] for a dedicated treatment.

### Scaled Dot-Product Attention

The fundamental attention operation used in the Transformer is:

    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V

where Q is the query matrix (sequence_length × d_k), K is the key matrix (sequence_length × d_k), and V is the value matrix (sequence_length × d_v). The scaling factor 1/sqrt(d_k) is critical: without it, dot products grow in magnitude with the dimension of the keys, pushing the softmax function into regions with very small gradients and thereby impeding learning.

### Multi-Head Attention

Rather than performing a single attention function over d_model-dimensional inputs, multi-head attention linearly projects queries, keys, and values *h* times with distinct learned projections, computes attention in parallel, and concatenates the results:

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_O
    head_i = Attention(Q * W_i^Q, K * W_i^K, V * W_i^V)

This allows the model to jointly attend to information from different representation subspaces at different positions — a capacity that a single averaged attention head would suppress. In the original Transformer, h = 8 attention heads are used, with d_k = d_v = d_model / h = 64.

Multi-head attention appears in three distinct roles within the Transformer:
- **Self-attention in the encoder**: each position attends to all positions in the same sequence.
- **Masked self-attention in the decoder**: each position attends only to earlier positions (autoregressive property).
- **Cross-attention in the decoder**: queries come from the decoder, while keys and values come from the encoder output.

### Attention vs. Recurrence

Self-attention layers offer several advantages over recurrent layers for sequence modeling:

- **Parallelism**: All positions can be processed simultaneously, requiring only O(1) sequential operations, compared to O(n) for RNNs.
- **Short path length**: The maximum path length between any two positions in a self-attention layer is O(1), compared to O(n) for RNNs. Shorter paths facilitate gradient flow and the learning of long-range dependencies.
- **Interpretability**: Attention weight matrices provide insight into which positions the model attends to, making behavior more transparent than opaque RNN hidden states.

Self-attention is faster than recurrence when the sequence length *n* is smaller than the representation dimensionality *d*, which is the common case in practice.

## Positional Encoding

Because the Transformer contains no recurrence or convolution, it has no inherent notion of sequence order. Positional information is injected by adding positional encodings to the input embeddings before the first layer. The original Transformer uses sinusoidal encodings:

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

where *pos* is the position in the sequence and *i* is the dimension index. Sinusoidal encodings have the property that the encoding at position *pos + k* is a linear function of the encoding at *pos*, enabling the model to learn to attend by relative positions. Learned positional embeddings are an alternative and produce similar results in practice.

## Backpropagation

[[Backpropagation]] (backprop) is the algorithm by which neural networks are trained. It computes the gradient of the loss function with respect to every weight in the network through an efficient application of the chain rule of calculus to the network's computational graph. Without backpropagation, computing gradients through networks with hundreds of layers would be computationally infeasible; backprop is O(n) in the number of parameters — the same asymptotic cost as the forward pass.

### Computational Graphs

The forward pass of a network is represented as a directed acyclic graph (DAG) in which each node corresponds to an operation (addition, multiplication, activation function application) and edges carry tensors flowing between operations. During [[backpropagation]]:

1. Perform a forward pass, storing intermediate activations at each node.
2. Compute the scalar loss at the output node.
3. Propag