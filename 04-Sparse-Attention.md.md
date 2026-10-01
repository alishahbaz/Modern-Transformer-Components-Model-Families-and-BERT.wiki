# 4. Sparse Attention

Full self-attention lets every token attend to every other token.

For sequence length $n$, the attention matrix has size:

```text
n x n
```

This gives a computational complexity of approximately:

```text
O(n^2)
```

This becomes expensive for long sequences.

---

## Full attention

In full attention, every token interacts with every other token.

Example for 5 tokens:

```text
Token 1 attends to: 1 2 3 4 5
Token 2 attends to: 1 2 3 4 5
Token 3 attends to: 1 2 3 4 5
Token 4 attends to: 1 2 3 4 5
Token 5 attends to: 1 2 3 4 5
```

Matrix view, where `1` means attention is allowed:

```text
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
1 1 1 1 1
```

---

## Sparse attention

Sparse attention restricts which tokens can attend to which other tokens.

A common form is **local attention** or **sliding-window attention**.

Each token attends only to nearby tokens within a window.

```mermaid
flowchart LR
A[Token 1] --> W1[Local window]
B[Token 2] --> W1
C[Token 3] --> W2[Local window]
D[Token 4] --> W2
E[Token 5] --> W3[Local window]
```

---

## Sliding-window attention

In sliding-window attention, each token looks only at a local window of neighboring tokens.

Example window size = 3:

```text
Token 1 attends to: 1 2 3
Token 2 attends to: 1 2 3
Token 3 attends to: 1 2 3 4
Token 4 attends to: 2 3 4 5
Token 5 attends to: 3 4 5
```

Matrix view:

```text
1 1 1 0 0
1 1 1 1 1
0 1 1 1 1
0 0 1 1 1
0 0 0 1 1
```

The exact pattern depends on implementation details.

---

## Why use sparse attention?

Sparse attention reduces cost.

If the window size is $w$, and $w$ is much smaller than $n$, the complexity can be closer to:

```text
O(nw)
```

instead of:

```text
O(n^2)
```

This makes long sequences much more practical.

---

## LongFormer

The LongFormer paper explored attention patterns for long sequences.

One important idea is combining:

- Local sliding-window attention
- Some global attention

This allows each token to see nearby context efficiently while still allowing important long-range information to flow.

---

## Local vs global attention

Many modern long-context models interleave:

| Layer type | Attention pattern |
|---|---|
| Local layer | Token attends only within a window |
| Global layer | Token attends to all tokens |

```mermaid
flowchart LR
L1[Local layer] --> G1[Global layer]
G1 --> L2[Local layer]
L2 --> G2[Global layer]
G2 --> L3[Local layer]
```

There is no single fixed recipe. Different models use different combinations.

---

## Receptive field analogy

In computer vision, a convolutional layer has a limited local receptive field. But when layers are stacked, information can travel over longer distances.

Sliding-window attention is similar.

A token may only directly attend to nearby tokens in one layer, but through multiple layers, information can propagate farther.

```mermaid
flowchart LR
A[Token A] --> B[Token B]
B --> C[Token C]
C --> D[Token D]
A -.indirect information flows through layers.-> D
```

This is related to the idea of a **receptive field** growing as depth increases.

---

## Practical note

Sparse attention is not just “mask after computing the full matrix.”

Efficient implementations avoid forming the full $n \times n$ matrix when possible. They use tiling, blockwise computation, and other tricks to compute only the necessary attention values.

---

## Key takeaway

Full attention is powerful but expensive.

Sparse attention reduces cost by limiting how far tokens attend.

**Sliding-window attention** is a common modern form of sparse attention, often combined with global attention in some layers.

---

[Previous: Layer Normalization](03-Layer-Normalization.md) | [Next: Attention Head Sharing](05-Attention-Head-Sharing.md) | [Home](Home.md)
