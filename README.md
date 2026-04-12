<img width="1625" height="906" alt="image" src="https://github.com/user-attachments/assets/ab1e8322-45b7-4def-b724-7d399cddd884" />


 
 ## Project structure:

<img width="1918" height="862" alt="image" src="https://github.com/user-attachments/assets/f9b4268d-da3e-45c5-a50d-3f298b81b61b" />

 
 ```
  LLM_wiki/
  ├── main.py                    # CLI entry (python main.py <command>)
  ├── pyproject.toml             # Dependencies
  ├── llm_wiki/
  │   ├── cli.py                 # click commands: init/ingest/query/lint
  │   ├── config.py              # Path constants, WikiSchema loader
  │   ├── prompts.py             # All Claude prompt templates
  │   ├── embeddings.py          # all-MiniLM-L6-v2 singleton wrapper
  │   ├── index.py               # EmbeddingIndex: cosine search over wiki
  │   ├── wiki.py                # WikiPage CRUD (markdown + YAML front matter)
  │   ├── ingest.py              # Route -> Synthesize -> Embed -> Index pipeline
  │   ├── query.py               # Embed query -> Retrieve pages -> Stream answer
  │   └── lint.py                # Orphans, broken xrefs, stale embeddings
  └── sources/
      ├── backprop_notes.md          # Demo: backpropagation concepts
      ├── attention_paper_excerpt.txt # Demo: Vaswani et al. attention
      └── transformer_applications.md # Demo: NLP, Vision, AlphaFold
      
```
  To run the full demo (once you have your API key):
  export ANTHROPIC_API_KEY=sk-ant-...

  python main.py init

  (LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py init
schema.json already exists - skipping.

Wiki initialized.
  Wiki dir:    C:\Users\nayak\Documents\LLM_wiki\wiki
  Sources dir: C:\Users\nayak\Documents\LLM_wiki\sources
  Schema:      C:\Users\nayak\Documents\LLM_wiki\wiki\.meta\schema.json

Next steps:
  1. Add source documents to sources/
  2. Run python main.py ingest sources/<file>
  3. Run python main.py query "your question"


 
  
  python main.py ingest sources/transformer_applications.md

  (LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py ingest C:\Users\nayak\Documents\LLM_wiki\sources\transformer_applications.md
────────────────────────────────────────────────────────── Ingesting: transformer_applications.md ──────────────────────────────────────────────────────────
  Relevant pages: applications, transformers, attention_mechanism
  Synthesizing → Applications...
  OK wiki/applications.md written
  Synthesizing → Transformers...
  OK wiki/transformers.md written
  Synthesizing → Attention Mechanism...
  OK wiki/attention_mechanism.md written
  OK Embeddings saved
  OK wiki/index.md updated
  OK wiki/log.md updated

Ingest complete.

python main.py ingest sources/attention_paper_excerpt.txt

(LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py ingest sources/attention_paper_excerpt.txt
────────────────────────────────────────────────────────── Ingesting: attention_paper_excerpt.txt ──────────────────────────────────────────────────────────
  Relevant pages: attention_mechanism, transformers, neural_networks, applications
  Synthesizing → Attention Mechanism...
  OK wiki/attention_mechanism.md written
  Synthesizing → Transformers...
  OK wiki/transformers.md written
  Synthesizing → Neural Networks...
  OK wiki/neural_networks.md written
  Synthesizing → Applications...
  OK wiki/applications.md written
  OK Embeddings saved
  OK wiki/index.md updated
  OK wiki/log.md updated

Ingest complete.

 python main.py ingest sources/backprop_notes.md

 (LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py ingest sources/backprop_notes.md
─────────────────────────────────────────────────────────────── Ingesting: backprop_notes.md ───────────────────────────────────────────────────────────────
  Relevant pages: backpropagation, neural_networks
  Synthesizing → Backpropagation...
  OK wiki/backpropagation.md written
  Synthesizing → Neural Networks...
  OK wiki/neural_networks.md written
  OK Embeddings saved
  OK wiki/index.md updated
  OK wiki/log.md updated

Ingest complete.

  # Key demo - RAG over compiled wiki, not raw docs:
  python main.py query "How does attention relate to neural network training?" --verbose


  (LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py query "How does attention relate to neural network training?" --verbose
                     Retrieved Wiki Pages
┏━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┓
┃ Rank  ┃ Page                ┃ Slug                ┃  Score ┃
┡━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━┩
│ 1     │ Neural Networks     │ neural_networks     │ 0.4971 │
├───────┼─────────────────────┼─────────────────────┼────────┤
│ 2     │ Attention Mechanism │ attention_mechanism │ 0.4652 │
├───────┼─────────────────────┼─────────────────────┼────────┤
│ 3     │ Transformers        │ transformers        │ 0.3823 │
├───────┼─────────────────────┼─────────────────────┼────────┤
│ 4     │ Backpropagation     │ backpropagation     │ 0.3760 │
├───────┼─────────────────────┼─────────────────────┼────────┤
│ 5     │ Applications        │ applications        │ 0.3371 │
└───────┴─────────────────────┴─────────────────────┴────────┘

╭──────────────────────────────────────────────────────────────────────── Question ────────────────────────────────────────────────────────────────────────╮
│ How does attention relate to neural network training?                                                                                                    │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

## Attention and Neural Network Training

Attention mechanisms relate to neural network training in several important ways:

### How Attention Functions During Training

Attention is a fully differentiable operation, meaning it can be trained end-to-end via **backpropagation**. The core formula:

`Attention(Q, K, V) = softmax(QK^T / √d_k) * V`

produces gradients that flow back through the softmax and linear projections, updating the learned weight matrices W_Q, W_K, and W_V [Attention Mechanism].

### The Scaling Problem and Training Stability

The scaling factor `1/√d_k` is specifically a **training consideration**: without it, dot products grow large in magnitude as key dimensionality increases, pushing the softmax into regions of very small gradients. This would impede learning by causing gradient flow problems during backpropagation [Neural Networks, Attention Mechanism].

### Advantages Over Recurrent Training

Attention improves training compared to RNNs in key ways [Transformers, Neural Networks]:

- **Parallelism**: All positions are processed simultaneously (O(1) sequential operations vs. O(n) for RNNs), dramatically speeding up training
- **Shorter gradient paths**: The maximum path length between any two positions is O(1) in self-attention vs. O(n) in RNNs — shorter paths mean gradients don't vanish over many steps, making **long-range dependencies easier to learn**
- **Interpretability**: Attention weight matrices reveal which positions the model attends to, offering insight into what the network has learned

### Multi-Head Attention and Representational Learning

Multi-head attention allows the model to **jointly learn** different types of relationships simultaneously — with a single head, averaging would suppress this capacity. Different heads can specialize in syntactic, semantic, or positional patterns during training [Attention Mechanism, Transformers].

In summary, attention is both a architectural component that enables richer learning and a mechanism specifically designed with training dynamics (gradient flow, parallelism) in mind.

Sources: Neural Networks, Attention Mechanism, Transformers


  python main.py lint

  (LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py lint
─────────────────────────────────────────────────────────────────────── Lint Report ────────────────────────────────────────────────────────────────────────

All checks passed.

Total pages checked: 5

(LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>


(LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py lint --deep

Running contradiction check (deep)...

Contradiction (applications <-> transformers):
After carefully comparing both pages, I found one factual contradiction:

**Notation for the output projection matrix in Multi-Head Attention:**

- **Page 1** writes: `MultiHead(Q, K, V) = Concat(head_1, ..., head_h) × W_O`
- **Page 2** writes: `MultiHead(Q, K, V) = Concat(head₁, …, head_h) W^O`

This is merely a notational difference (W_O vs. W^O) and not a substantive contradiction.

**No substantive factual contradictions found.** Both pages are consistent on all key claims: the year of introduction (2017), the authors (Vaswani et al.),
the paper title ("Attention Is All You Need"), the encoder-decoder structure, the number of stacked layers (N=6), the causal masking behavior in the
decoder, the attention formula including the √d_k scaling factor and its purpose, and the multi-head attention formulation.
─────────────────────────────────────────────────────────────────────── Lint Report ────────────────────────────────────────────────────────────────────────

All checks passed.

Total pages checked: 5

(LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py lint --fix

Re-embedding all pages...
  OK Re-embedded applications
  OK Re-embedded attention_mechanism
  OK Re-embedded backpropagation
  OK Re-embedded neural_networks
  OK Re-embedded transformers
All embeddings updated.
─────────────────────────────────────────────────────────────────────── Lint Report ────────────────────────────────────────────────────────────────────────

All checks passed.

Total pages checked: 5


python main.py status

(LLM_wiki) C:\Users\nayak\Documents\LLM_wiki>python main.py status
─────────────────────────────────────────────────────────────────────── Wiki Status ────────────────────────────────────────────────────────────────────────

Wiki pages: 5
Schema pages: 5
Wiki name: ML Fundamentals
Source files: 3
Embedded pages: 5 (model: text-embedding-3-small)

                                         Wiki Pages
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Slug                ┃ Title               ┃ Tags                            ┃ Updated    ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ applications        │ Applications        │ ml, applications                │ 2026-04-12 │
│ attention_mechanism │ Attention Mechanism │ ml, nlp, deep-learning          │ 2026-04-12 │
│ backpropagation     │ Backpropagation     │ ml, deep-learning, optimization │ 2026-04-12 │
│ neural_networks     │ Neural Networks     │ ml, deep-learning               │ 2026-04-12 │
│ transformers        │ Transformers        │ ml, nlp, deep-learning          │ 2026-04-12 │
└─────────────────────┴─────────────────────┴─────────────────────────────────┴────────────┘

Recent activity (last 5):
  2026-04-12 14:25:17 UTC - Ingest: transformer_applications.md
  2026-04-12 14:28:14 UTC - Ingest: attention_paper_excerpt.txt
  2026-04-12 14:43:06 UTC - Ingest: backprop_notes.md
