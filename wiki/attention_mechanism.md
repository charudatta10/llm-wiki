---
slug: attention_mechanism
sources:
- transformer_applications.md
- attention_paper_excerpt.txt
tags:
- ml
- nlp
- deep-learning
title: Attention Mechanism
updated: '2026-04-12T14:26:21.174095+00:00'
---

# Attention Mechanism

The **attention mechanism** is the central computational innovation underlying the [[transformers]] family of neural network models. First proposed in its modern scaled dot-product form by Vaswani et al. (2017) in "Attention Is All You Need," it provides a flexible method for dynamically weighting the relevance of different input elements when constructing representations, replacing the fixed sequential processing of recurrent architectures. Attention mechanisms now power systems spanning natural language processing, computer vision, biology, and audio — making them among the most broadly applied components in contemporary machine learning.

## Core Intuition

Classical neural sequence models (RNNs, LSTMs) compress all prior context into a fixed-size hidden state, creating an information bottleneck. Attention solves this by allowing any position in a sequence to directly query and aggregate information from all other positions, with the strength of each connection determined dynamically by content. This enables parallel computation over entire sequences and the learning of long-range dependencies without vanishing gradient constraints (see [[backpropagation]]).

A key advantage over recurrent architectures is the reduction in the path length between distant positions: in an RNN, a signal must traverse O(n) sequential steps to travel between positions separated by n tokens, whereas in self-attention any two positions interact in O(1) sequential operations, regardless of their distance. This property is crucial for learning long-range dependencies, and was among the primary motivations cited by Vaswani et al. (2017) for dispensing with recurrence entirely. Self-attention is also more interpretable in principle, as the attention weight matrices explicitly indicate which positions the model attends to when forming each representation.

## Queries, Keys, and Values

The attention mechanism is parameterized by three learned projections applied to input representations. Formally, attention maps a query and a set of key-value pairs to an output:

- **Query (Q)**: Represents what a given position is "looking for."
- **Key (K)**: Represents what each position "offers" or "advertises."
- **Value (V)**: Represents the actual content to be retrieved and aggregated.

The output is computed as a weighted sum of the value vectors, where the weight assigned to each value is determined by a compatibility function of the query with the corresponding key. Given input matrix **X**, these are computed as linear projections:

  Q = X W_Q,   K = X W_K,   V = X W_V

where W_Q, W_K, W_V are learned weight matrices. In the original Transformer, Q, K, and V are matrices of shape (sequence_length × d_k), (sequence_length × d_k), and (sequence_length × d_v) respectively, with d_k and d_v denoting the key/query and value dimensionalities.

## Scaled Dot-Product Attention

The standard formulation computes attention as:

  Attention(Q, K, V) = softmax( Q K^T / √d_k ) V

where d_k is the dimensionality of the key vectors. The scaling factor 1/√d_k prevents the dot products from growing large in magnitude when d_k is high, which would push the softmax into regions of extremely small gradients — a phenomenon that becomes increasingly problematic as the dimensionality of key representations grows. The softmax produces a probability distribution (the **attention weights**) over all positions, and the output is a weighted sum of the value vectors. This operation is fully differentiable and trainable end-to-end via [[backpropagation]].

In the original Transformer implementation, Vaswani et al. used h = 8 attention heads with d_k = d_v = d_model / h = 64, within a model of overall dimension d_model = 512.

### Self-Attention vs. Cross-Attention

- **Self-attention**: Queries, keys, and values all derive from the same sequence. Each token attends to all other tokens in the same sequence, enabling the model to build contextually enriched representations. This is the mechanism used within transformer encoders and decoders.
- **Cross-attention**: Queries come from one sequence (e.g., the decoder state) while keys and values come from another (e.g., the encoder output). This is used in encoder-decoder architectures for tasks like machine translation, where the decoder must attend to source representations when generating each output token. In the original Transformer, each decoder layer contains a cross-attention sub-layer that attends over the full encoder output stack. Whisper, the encoder-decoder transformer for speech recognition, employs cross-attention between audio encoder states and the text decoder.

### Causal (Masked) Self-Attention

In autoregressive generation, future tokens must not influence past positions. This is enforced by applying a causal mask — setting attention logits for disallowed (future) positions to −∞ before the softmax, ensuring zero weight. Concretely, position i is restricted to attending only to positions ≤ i, preserving the autoregressive property. Decoder-only language models such as the GPT series rely exclusively on this masked self-attention variant, enabling next-token prediction at scale. The original Transformer decoder also employs masked self-attention in its first sub-layer for the same reason.

### Bidirectional Attention

When no masking is applied, every token attends to every other token in both directions. This **bidirectional attention** is used in encoder-only models such as BERT, where understanding rather than generation is the goal. Bidirectional attention yields richer contextual representations and excels at tasks such as question answering, named entity recognition, and sentence classification.

## Multi-Head Attention

Rather than computing a single attention function, multi-head attention runs h parallel attention operations ("heads") on different learned linear projections of Q, K, and V:

  MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W_O

  where head_i = Attention(Q W_Qi, K W_Ki, V W_Vi)

Each head operates in a lower-dimensional subspace (dimension d_model / h), so the total computational cost remains comparable to single-head attention at full dimension. The outputs of all heads are concatenated and projected by W_O back to d_model.

**Why multiple heads?** With a single attention head, the output is an average over all attended positions, which inhibits the model's ability to specialize attention to distinct relationship types simultaneously. Multiple heads allow the model to jointly attend to information from different representation subspaces at different positions — different heads can specialize in attending to syntactic dependencies, semantic similarity, positional proximity, or coreference — within a single layer. Empirical analyses of trained transformers confirm that individual heads develop interpretable specializations. Multi-head attention thus provides representational richness that a single attention distribution cannot capture.

In the original Transformer, h = 8 heads are used, with each head operating at d_k = d_v = 64 for a total model dimension of 512.

## Positional Encoding

Self-attention is permutation-equivariant: it has no inherent notion of token order, because the dot-product compatibility between any two positions is computed solely from their content vectors. To inject sequence position information, **positional encodings** are added to the input embeddings before the first attention layer.

The original Transformer used sinusoidal functions of varying frequencies:

  PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
  PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))

where pos is the position and i is the dimension index. This formulation allows the model to learn to attend by relative positions, since PE(pos + k) can be expressed as a linear function of PE(pos) for any fixed offset k. Many subsequent architectures (e.g., RoPE, ALiBi) use learned or relative positional encodings to improve generalization to longer sequences than seen during training.

## Attention in the Transformer Architecture

The original Transformer, proposed by Vaswani et al. (2017) as a sequence transduction model, uses an encoder-decoder structure in which both encoder and decoder are stacks of N = 6 identical layers. Attention is the primary connectivity mechanism throughout.

### Encoder

Each encoder layer contains two sub-layers:
1. Multi-head self-attention (bidirectional — all positions attend to all others)
2. Position-wise feed-forward network (two linear transformations with a ReLU activation)

Each sub-layer is wrapped with a residual connection and layer normalization, yielding output: LayerNorm(x + Sublayer(x)). Stacking 6 such layers allows the encoder to build progressively more abstract representations of the input sequence.

### Decoder

Each decoder layer contains three sub-layers:
1. Masked multi-head self-attention (causal — position i attends only to positions