---
slug: transformers
sources:
- transformer_applications.md
- attention_paper_excerpt.txt
tags:
- ml
- nlp
- deep-learning
title: Transformers
updated: '2026-04-12T14:27:00.537630+00:00'
---

# Transformers

The **Transformer** is a neural network architecture introduced by Vaswani et al. in the landmark 2017 paper *"Attention Is All You Need."* It replaced recurrent and convolutional sequence models with a mechanism based entirely on self-attention, enabling massively parallel training and superior modeling of long-range dependencies. Since its introduction, the Transformer has become the dominant architecture across machine learning, reshaping natural language processing, computer vision, biology, audio, and multimodal learning.

## Architecture Overview

The original Transformer follows an **encoder-decoder** structure designed for sequence-to-sequence tasks such as machine translation. Both the encoder and decoder are composed of stacked, identical layers — specifically N = 6 identical layers each in the original paper — with the encoder transforming an input sequence into a continuous representation and the decoder generating an output sequence autoregressively from that representation.

The full architecture can be summarized as:

- **Input Embedding + Positional Encoding** → stacked Encoder Layers → encoded memory
- **Output Embedding + Positional Encoding** → stacked Decoder Layers (attending to encoder memory) → linear projection + softmax → output probabilities

Modern variants deviate from this full encoder-decoder design, using encoder-only or decoder-only configurations depending on the task.

## Self-Attention and Multi-Head Attention

The core computational primitive of the Transformer is **scaled dot-product attention**. The mechanism maps a query and a set of key-value pairs to an output, where queries, keys, and values are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is determined by a compatibility function of the query with the corresponding key.

Given queries **Q**, keys **K**, and values **V** (all derived by linear projection of input embeddings), with matrix dimensions (sequence_length × d_k) for Q and K, and (sequence_length × d_v) for V:

Attention(**Q**, **K**, **V**) = softmax(**QK**ᵀ / √d_k) **V**

where d_k is the dimensionality of the key vectors. The scaling factor √d_k prevents the dot products from growing large in magnitude, which would push softmax into regions of extremely small gradients — a particularly important consideration as d_k increases.

**Multi-head attention** runs h parallel attention heads, each with its own learned projections W_i^Q, W_i^K, W_i^V, and concatenates their outputs before a final linear projection W^O:

MultiHead(**Q**, **K**, **V**) = Concat(head₁, …, head_h) **W**^O

where head_i = Attention(**Q** W_i^Q, **K** W_i^K, **V** W_i^V)

This allows the model to jointly attend to information from different representation subspaces at different positions, capturing richer relational structure than a single attention operation — with a single head, averaging would inhibit this joint representation. In the original paper, h = 8 attention heads were used, with d_k = d_v = d_model / h = 64.

### Encoder Self-Attention

In the encoder, every token attends to every other token in the input sequence (bidirectional attention). This allows each position to build a representation informed by full context.

### Decoder Masked Self-Attention

In the decoder, a **causal mask** prevents each position from attending to future positions, ensuring position i can only attend to positions ≤ i. This preserves the autoregressive property required for generation. The decoder also contains a **cross-attention** sublayer where decoder queries attend to encoder keys and values, allowing the decoder to draw on the full encoded input.

## Encoder and Decoder Layers

Each **encoder layer** consists of:
1. Multi-head self-attention sublayer
2. Position-wise feed-forward network (FFN)

Each sublayer is wrapped with a residual connection and layer normalization: output = LayerNorm(x + Sublayer(x)).

Each **decoder layer** consists of:
1. Masked multi-head self-attention sublayer
2. Cross-attention sublayer (queries from decoder, keys/values from encoder)
3. Position-wise feed-forward network

The **feed-forward network** applied identically to each position is typically a two-layer MLP with a ReLU or GELU activation:

FFN(x) = max(0, x**W**₁ + b₁)**W**₂ + b₂

with an expanded inner dimension (commonly 4× the model dimension).

## Positional Encoding

Unlike recurrent networks, the Transformer processes all positions in parallel and has no inherent notion of sequence order. **Positional encodings** are added to the input embeddings to inject positional information. The original paper used fixed sinusoidal encodings:

PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

where pos is the position and i indexes the dimension. These encodings allow the model to generalize to sequence lengths not seen during training, and enable the model to learn to attend by relative positions. Many modern Transformers instead use **learned positional embeddings** or more sophisticated schemes such as **Rotary Position Embeddings (RoPE)** or **ALiBi** (Attention with Linear Biases), which improve length generalization.

## Why Self-Attention Over Recurrence

The original paper provided a principled comparison of self-attention against recurrent and convolutional layers. Key advantages of self-attention include:

- **Parallelism**: All positions can attend to all other positions in O(1) sequential operations, compared to O(n) for RNNs, which must propagate information step by step.
- **Short path lengths**: The maximum path length between any two positions is O(1) in self-attention versus O(n) for RNNs. Shorter paths are crucial for learning long-range dependencies, as gradients (see [[backpropagation]]) do not need to traverse many intermediate steps.
- **Computational efficiency**: Self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d, which is the common case in practice.
- **Interpretability**: Attention weights provide a degree of transparency, showing which positions the model attends to when forming each representation.

## Empirical Results (Original Paper)

On standard machine translation benchmarks, the Transformer achieved state-of-the-art results with substantially reduced training time:

- **WMT 2014 English-to-German**: Transformer (big) achieved 28.4 BLEU, surpassing the best previously reported result by +2.0 BLEU points.
- **WMT 2014 English-to-French**: Transformer (big) achieved 41.0 BLEU, trained in 3.5 days on 8 P100 GPUs — a significant reduction in compute relative to prior ensemble models.

These results established the Transformer as the new standard for sequence transduction tasks.

## Architectural Variants

### Encoder-Only Models

Encoder-only Transformers use bidirectional self-attention over the full input and are best suited for understanding and classification tasks. **BERT** (Bidirectional Encoder Representations from Transformers, Google) is the canonical example. BERT is pre-trained on two objectives:

1. **Masked Language Modeling (MLM)**: 15% of input tokens are randomly masked; the model predicts the masked tokens from context.
2. **Next Sentence Prediction (NSP)**: the model predicts whether sentence B follows sentence A in the original corpus.

Because every token attends to every other token, BERT excels at tasks requiring full-context understanding: question answering, named entity recognition, and sentence classification.

### Decoder-Only Models

Decoder-only Transformers apply causal (autoregressive) self-attention and are optimized for language generation. The **GPT series** (OpenAI) exemplifies this approach:

- **GPT-1** (2018): 117M parameters, pre-trained on BooksCorpus; demonstrated that transfer learning via unsupervised pre-training is effective for NLP.
- **GPT-2** (2019): 1.5B parameters; exhibited zero-shot task performance across diverse benchmarks.
- **GPT-3** (2020): 175B parameters; few-shot in-context learning emerged without any gradient updates, enabling the model to solve novel tasks from a handful of examples in the prompt.
- **GPT-4** (2023): Multimodal inputs; near-human performance on professional and academic exams.

The central insight of the GPT line