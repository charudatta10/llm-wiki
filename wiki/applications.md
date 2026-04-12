---
slug: applications
sources:
- transformer_applications.md
- attention_paper_excerpt.txt
tags:
- ml
- applications
title: Applications
updated: '2026-04-12T14:28:10.781038+00:00'
---

# Applications

Real-world uses of transformers and deep learning in NLP, vision, and biology. Since the introduction of the [[transformers]] architecture in 2017, transformer-based models have become the dominant model family across machine learning domains — initially conquering natural language processing, then spreading to computer vision, biology, audio, and multimodal applications. These models are built upon foundational principles described in [[neural_networks]] and trained via [[backpropagation]].

The original [[transformers]] proposed by Vaswani et al. (2017) dispensed entirely with recurrence and convolution, relying solely on [[attention_mechanism]]s. Its encoder-decoder structure — stacks of multi-head self-attention layers, position-wise feed-forward networks, residual connections, and layer normalization — established the template that all subsequent application domains have adapted, extended, or modified.

---

## Natural Language Processing (NLP)

### Language Models: GPT Series (OpenAI)

GPT (Generative Pre-trained Transformer) applies the transformer decoder to language modeling via unsupervised pre-training followed by task-specific fine-tuning. The core training objective is next-token prediction. The decoder-only architecture employs masked self-attention, ensuring that position *i* can only attend to positions ≤ *i* — directly inheriting the causal masking introduced in the original [[transformers]] to prevent information leakage from future tokens during autoregressive generation.

| Model | Year | Parameters | Key Contribution |
|-------|------|------------|-----------------|
| GPT-1 | 2018 | 117M | Demonstrated transfer learning for NLP via pre-training on BooksCorpus |
| GPT-2 | 2019 | 1.5B | Zero-shot task performance across diverse benchmarks |
| GPT-3 | 2020 | 175B | Few-shot in-context learning without gradient updates |
| GPT-4 | 2023 | Undisclosed | Multimodal inputs; near-human performance on professional exams |

The central finding of this line of work is that next-token prediction at massive scale yields emergent reasoning capabilities not explicitly trained for — including code generation, logical inference, and analogical reasoning (see [[#emergent-capabilities]]).

### Bidirectional Models: BERT (Google)

BERT (Bidirectional Encoder Representations from Transformers) uses an encoder-only transformer with two pre-training objectives:

1. **Masked Language Modeling (MLM)**: 15% of input tokens are randomly masked; the model must predict the original tokens from bidirectional context.
2. **Next Sentence Prediction (NSP)**: The model predicts whether sentence B naturally follows sentence A in a document.

Because every token attends to every other token in both directions — enabled by the unrestricted (non-causal) self-attention in the encoder sublayers — BERT excels at natural language understanding tasks: question answering, named entity recognition (NER), and sentence classification. This contrasts with the unidirectional (left-to-right) masked attention used in the GPT series. The multi-head attention formulation underlying both architectures is:

    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W_O
    head_i = Attention(Q × W_i^Q, K × W_i^K, V × W_i^V)
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) × V

The scaling factor *sqrt(d_k)* prevents dot products from growing large in magnitude as dimensionality increases, which would otherwise push the softmax into regions with vanishingly small gradients and impede learning via [[backpropagation]]. BERT's architecture is described more fully in [[transformers]].

### Instruction-Following: RLHF

Models such as InstructGPT and Claude are trained with Reinforcement Learning from Human Feedback (RLHF), a multi-stage pipeline:

1. Pre-train a large transformer language model on broad text corpora.
2. Supervised fine-tuning on curated human-written demonstrations.
3. Train a reward model on human preference comparisons between model outputs.
4. Fine-tune the language model with Proximal Policy Optimization (PPO) to maximize the reward model score.

RLHF aligns model outputs with human preferences, producing models that follow instructions and refuse harmful requests more reliably than base language models. The reward modeling step introduces a learned proxy for human judgment, which is then optimized via policy gradient methods grounded in the principles covered in [[backpropagation]].

### Machine Translation: Original Transformer Results

The original Vaswani et al. (2017) [[transformers]] was itself an NLP application, demonstrating that attention-only architectures could surpass prior state-of-the-art recurrent and convolutional sequence transduction models on machine translation benchmarks:

- **WMT 2014 English-to-German**: 28.4 BLEU — a gain of +2.0 over the best prior result at the time.
- **WMT 2014 English-to-French**: 41.0 BLEU — achieved by training for 3.5 days on 8 P100 GPUs.

These results established that replacing recurrence with self-attention yields qualitative benefits beyond raw performance: path lengths between distant positions collapse from O(n) in RNNs to O(1) in self-attention, making long-range dependency learning substantially more tractable. All positions can attend to all other positions in a constant number of sequential operations, a property that proved critical for subsequent scaling in both NLP and other domains.

---

## Computer Vision

### Vision Transformer (ViT) — Google Brain, 2020

ViT applies the transformer encoder directly to images by decomposing them into fixed-size patches (typically 16×16 pixels), linearly projecting each patch into an embedding vector, and treating the resulting sequence analogously to token embeddings in NLP. A learnable `[CLS]` token is prepended; its final-layer representation is passed to a classification head. Sinusoidal or learned positional encodings — analogous to the positional encodings in the original [[transformers]] — are added to patch embeddings to preserve spatial order, since the self-attention operation itself is permutation-invariant.

    Image → split into N patches → linear projection → + position embeddings
          → transformer encoder → [CLS] representation → classification head

**Key finding**: ViT matches or exceeds CNN performance when trained on very large datasets (e.g., JFT-300M with ~300 million images), but underperforms CNNs on smaller datasets. This is attributed to the absence of the inductive biases built into convolutional architectures (translational equivariance, locality), which transformers must learn entirely from data. The [[attention_mechanism]] replaces convolution as the primary feature-extraction operation, making ViT's performance strongly data-dependent in a way that convolutional models are not.

### DALL·E and Diffusion Transformers

Generative image models such as DALL·E 2 and Stable Diffusion integrate transformers with diffusion-based generation. The **Diffusion Transformer (DiT)** replaces the conventional U-Net backbone in latent diffusion models with a pure transformer operating over latent image patches, demonstrating that scaling laws familiar from NLP extend to image generation. Text conditioning is handled through cross-attention between a language encoder and the image latent sequence — directly applying the encoder-decoder cross-attention sublayer of the original [[transformers]], wherein the decoder queries attend to keys and values derived from a separate encoder representation. This architectural unification — replacing task-specific inductive priors (e.g., U-Net's hierarchical convolutions) with general-purpose attention — is a recurring theme across the history of transformer adoption in new domains.

---

## Biology: AlphaFold 2

AlphaFold 2 (DeepMind, 2021) solved the 50-year-old protein structure prediction problem, achieving experimental-level accuracy on the CASP14 benchmark — a milestone widely regarded as one of the most significant applications of deep learning to science.

### Architecture

**Evoformer**: A novel transformer block that jointly processes two complementary representations:
- **(a) Multiple Sequence Alignment (MSA) representations**: captures co-evolutionary signals across homologous sequences from many organisms.
- **(b) Pairwise residue distance representations**: captures spatial relationships between all pairs of amino acid residues.

Evoformer applies row-wise and column-wise attention across these two coupled data structures, enabling information to flow bidirectionally between the sequence-level and pairwise-spatial contexts. The multi-head attention formulation is retained from the original [[transformers]], but the objects being attended over — rows