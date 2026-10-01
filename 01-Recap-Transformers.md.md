# 1. Recap: Transformers

This page gives a quick recap of the Transformer basics introduced in Lecture 1.

---

## Self-attention in one sentence

**Each token attends to all other tokens by comparing a query to keys and then using the corresponding values.**

---

## Queries, keys, and values

In self-attention:

| Symbol | Meaning |
|---|---|
| $Q$ | Query: “What am I looking for?” |
| $K$ | Key: “What can I match against?” |
| $V$ | Value: “What information should I pass forward?” |

A token’s query is compared against other tokens’ keys. The resulting attention weights decide how much of each value should be mixed into the output.

---

## Attention formula

The self-attention operation is:

$$
Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

This is heavily optimized on modern hardware because it is based on large matrix multiplications.

---

## Original Transformer architecture

The original Transformer was introduced for machine translation.

```mermaid
flowchart LR
Source[Source text] --> Enc[Encoder]
Enc --> EncOut[Encoder output]
Target[Target text] --> Dec[Decoder]
EncOut --> Cross[Cross-attention]
Dec --> Cross
Cross --> Out[Target prediction]
```

Conceptually:

- The **encoder** processes the input sequence.
- The **decoder** generates the output sequence.
- The decoder uses **masked self-attention** to prevent cheating during training.
- The decoder also uses **cross-attention** to attend to encoder outputs.

---

## Multi-head attention

Multi-head attention runs several attention “heads” in parallel.

Each head has its own projection matrices for:

- Query
- Key
- Value

After the heads compute attention, their outputs are concatenated and projected again.

```mermaid
flowchart LR
X[Input] --> Q[Query projections]
X --> K[Key projections]
X --> V[Value projections]
Q --> H[Attention heads]
K --> H
V --> H
H --> Concat[Concatenate]
Concat --> Out[Output projection]
```

Each head can learn a different way to look at relationships between tokens.

---

## Example: attention maps

In the Transformer paper, attention maps show which tokens receive high attention weight.

For example, if the token is `its`, the model may attend strongly to:

| Focused token | Attended token | Why it makes sense |
|---|---|---|
| `its` | `law` | `its` may refer to `law` |
| `its` | `application` | `its` may also refer to `application` |

Different heads can focus on different kinds of relationships.

---

## Key takeaway

The Transformer’s core mechanism is self-attention. Modern models still use this idea, but they often change:

- How position is encoded
- How normalization is applied
- How much attention each token can see
- Whether key/value projections are shared

---

[Previous: Home](Home.md) | [Next: Position Embeddings](02-Position-Embeddings.md) | [Home](Home.md)