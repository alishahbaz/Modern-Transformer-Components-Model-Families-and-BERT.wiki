# Home.md

# Home

Welcome to the Lecture 2 wiki.

This lecture explains how the original Transformer architecture from 2017 has evolved into the architectures used by many modern language models.

The key idea is that **most modern models are still based on the original Transformer**, but several components have been modified or improved:

- Position embeddings
- Normalization
- Attention patterns
- Attention head sharing
- Model architecture families

---

## Learning map

```mermaid
flowchart TD
H[Home] --> R[01 Recap: Transformers]
R --> P[02 Position Embeddings]
P --> N[03 Layer Normalization]
N --> S[04 Sparse Attention]
S --> A[05 Attention Head Sharing]
A --> M[06 Transformer-Based Models]
M --> B[07 BERT Deep Dive]
B --> F[08 BERT Finetuning]
F --> E[09 BERT Extensions]
```

---

## Core Transformer formula

The self-attention formula from the original Transformer paper is:

$$
Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

Where:

- $Q$ = queries
- $K$ = keys
- $V$ = values
- $d_k$ = key dimension, used to scale the dot product

---

## High-level story of the lecture

1. **Transformers let every token attend to every other token.**
2. **Position information must be added manually** because self-attention itself does not know token order.
3. **Modern models often apply position information directly inside attention**, for example with RoPE.
4. **Normalization was improved** from post-norm to pre-norm, and often from LayerNorm to RMSNorm.
5. **Full attention is expensive**, so sparse or sliding-window attention is used in some long-context models.
6. **Modern models often share key/value projections** to reduce memory, especially during decoding.
7. **BERT is an encoder-only Transformer** designed for classification-like tasks using bidirectional representations.
8. **DistilBERT and RoBERTa improve BERT** through distillation, training changes, and simplified objectives.

---

## Main pages

| Topic | Page |
|---|---|
| Recap | [01-Recap-Transformers.md](01-Recap-Transformers.md) |
| Position embeddings | [02-Position-Embeddings.md](02-Position-Embeddings.md) |
| Normalization | [03-Layer-Normalization.md](03-Layer-Normalization.md) |
| Sparse attention | [04-Sparse-Attention.md](04-Sparse-Attention.md) |
| Head sharing | [05-Attention-Head-Sharing.md](05-Attention-Head-Sharing.md) |
| Model families | [06-Transformer-Based-Models.md](06-Transformer-Based-Models.md) |
| BERT | [07-BERT-Deep-Dive.md](07-BERT-Deep-Dive.md) |
| BERT finetuning | [08-BERT-Finetuning.md](08-BERT-Finetuning.md) |
| BERT extensions | [09-BERT-Extensions.md](09-BERT-Extensions.md) |

---

[Previous: README](README.md) | [Next: Recap: Transformers](01-Recap-Transformers.md) | [Home](Home.md)