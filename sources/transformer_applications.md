# Transformer Applications Across Domains

## Overview

Since the introduction of the Transformer architecture in 2017, it has become the
dominant model family across machine learning domains — initially conquering NLP, then
spreading to computer vision, biology, audio, and multimodal applications.

## Natural Language Processing (NLP)

### Language Models: GPT Series (OpenAI)
GPT (Generative Pre-trained Transformer) applies the transformer decoder to language
modeling via unsupervised pre-training followed by fine-tuning.

- **GPT-1** (2018): 117M parameters, pre-trained on BooksCorpus, showed transfer learning works for NLP.
- **GPT-2** (2019): 1.5B parameters, demonstrated zero-shot task performance.
- **GPT-3** (2020): 175B parameters, few-shot learning emerged without gradient updates.
- **GPT-4** (2023): Multimodal, near-human benchmark performance on professional exams.

Key idea: next-token prediction at massive scale yields emergent reasoning capabilities.

### Bidirectional Models: BERT (Google)
BERT (Bidirectional Encoder Representations from Transformers) uses the encoder-only
transformer with two pre-training objectives:

1. **Masked Language Modeling (MLM)**: randomly mask 15% of tokens; predict them.
2. **Next Sentence Prediction (NSP)**: predict if sentence B follows sentence A.

BERT's bidirectional attention (every token attends to every other token) makes it
excellent for understanding tasks: question answering, NER, sentence classification.

### Instruction-Following: RLHF
Models like InstructGPT and Claude are trained with Reinforcement Learning from Human
Feedback (RLHF): pre-train transformer → supervised fine-tuning on demonstrations →
train reward model → PPO to maximize reward model score. This aligns output with
human preferences.

## Computer Vision

### Vision Transformer (ViT) — Google Brain, 2020
ViT applies the transformer encoder directly to images by splitting them into fixed-size
patches (e.g., 16×16 pixels), linearly projecting each patch, and treating the sequence
of patch embeddings like token embeddings.

Architecture:
  Image → split into N patches → linear projection → + position embeddings
  → transformer encoder → [CLS] token representation → classification head

Key finding: ViT matches or exceeds CNN performance when trained on large datasets
(JFT-300M), but requires more data than CNNs for small datasets (inductive biases matter).

### DALL·E and Diffusion Transformers
Image generation models (DALL·E 2, Stable Diffusion) use transformers as the backbone
of diffusion models. DiT (Diffusion Transformer) replaces the U-Net backbone with a
pure transformer operating on latent patches.

## Biology: AlphaFold 2

AlphaFold 2 (DeepMind, 2021) solved the 50-year-old protein structure prediction
problem, achieving experimental accuracy on CASP14.

Architecture highlights:
- **Evoformer**: a novel transformer block that jointly processes:
  (a) Multiple Sequence Alignment (MSA) representations
  (b) Pairwise residue distance representations
  using row-wise and column-wise attention
- **Structure Module**: outputs 3D backbone coordinates using invariant point attention (IPA)

AlphaFold demonstrated that transformer attention can learn the evolutionary constraints
encoded in protein sequences — contact maps emerge naturally from co-evolutionary patterns.

## Audio: Whisper and Music Generation

**Whisper** (OpenAI, 2022): encoder-decoder transformer for speech recognition,
trained on 680K hours of weakly supervised audio. Encoder processes log-mel spectrograms;
decoder generates transcriptions autoregressively.

**MusicLM / AudioLM** (Google): hierarchical transformer models that generate coherent
long-form audio by predicting discrete audio tokens at multiple temporal scales.

## Key Scaling Observations (Chinchilla Law)

Hoffman et al. (2022) showed that most large language models were undertrained relative
to their size. Optimal training:
  N_optimal ∝ C^0.5   (model parameters)
  D_optimal ∝ C^0.5   (training tokens)

For a fixed compute budget C, optimal models should train roughly equal tokens to
parameters — contradicting the prior practice of training large models on few tokens.

## Emergent Capabilities

As transformers scale, new capabilities emerge that are absent in smaller models:
- In-context learning (few-shot learning without weight updates)
- Chain-of-thought reasoning
- Tool use and code generation
- Instruction following

These capabilities are not explicitly trained for — they emerge from next-token
prediction at sufficient scale, suggesting transformers learn compressed world models.
