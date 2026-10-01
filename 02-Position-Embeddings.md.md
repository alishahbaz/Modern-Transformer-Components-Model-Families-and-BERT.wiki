# 2. Position Embeddings

Self-attention does not naturally know the order of tokens.

If you permute the input tokens, standard self-attention may produce a permuted but equivalent set of relationships. Therefore, we need to inject position information.

---

## Why position matters

Words that are close together are usually more related than words that are far apart.

For example:

```text
The dog chased the cat
```

The model should know that `chased` is closer to `dog` and `cat` than to other distant tokens.

---

## Original Transformer: learned position embeddings

The original paper proposed adding a position embedding to each token embedding.

```mermaid
flowchart LR
T[Token embedding] --> Add[Add]
P[Position embedding] --> Add
Add --> Input[Final input embedding]
```

For example:

```text
"a" + position_1_embedding
```

Each position has its own learned embedding vector.

---

### Pros of learned position embeddings

- The model can learn position patterns directly from data.
- Simple to implement.

### Cons of learned position embeddings

- Limited to the maximum sequence length seen during training.
- Can overfit to position-specific patterns in the training set.
- If you see a longer sequence at inference time, you do not have learned embeddings for the new positions.

---

## Sinusoidal position embeddings

The original paper also proposed a deterministic formula using sine and cosine.

For position $m$ and dimension index $i$:

```text
PE(m, 2i)     = sin(m / 10000^(2i / d_model))
PE(m, 2i + 1) = cos(m / 10000^(2i / d_model))
```

Equivalently, define:

```text
omega_i = 1 / 10000^(2i / d_model)
```

Then:

```text
PE(m, 2i)     = sin(omega_i * m)
PE(m, 2i + 1) = cos(omega_i * m)
```

---

## Why sine and cosine make sense

The important property is that the dot product between two position embeddings depends on their **relative distance**.

For positions $m$ and $n$, the similarity depends on terms like:

```text
cos(omega_i * (m - n))
```

This means:

- If $m = n$, the embeddings are most similar.
- If the positions are farther apart, the similarity generally decreases, though oscillations can appear.

```mermaid
flowchart LR
M[Position m embedding] --> Dot[Dot product]
N[Position n embedding] --> Dot
Dot --> Rel[Similarity depends on relative distance]
```

This matches the intuition that nearby tokens should be more similar.

---

## Frequency intuition

Low dimensions have higher frequency.

High dimensions have lower frequency.

```text
Low dimension:   fast oscillation
High dimension:  slow oscillation
```

This gives the model a kind of positional code with both fine-grained and coarse-grained information.

---

## Modern direction: put position information inside attention

The original method added position embeddings to the input.

Modern methods often prefer to affect the **attention scores directly**, because that is where token similarity is computed.

---

## T5 relative position bias

T5 introduces a learned relative position bias.

Instead of only adding position embeddings to the input, T5 adds a learned bias to the attention logits before the softmax.

```mermaid
flowchart LR
QK[QK^T] --> Add[Add relative bias]
Bias[Bias from distance buckets] --> Add
Add --> Softmax[Softmax]
Softmax --> V[Multiply by V]
```

The bias depends on the relative distance between positions.

This allows the model to learn how much to favor nearby or distant tokens.

---

## ALiBi: Attention with Linear Biases

ALiBi uses a deterministic linear bias based on relative distance.

Instead of learning position biases, ALiBi applies a fixed linear penalty or bonus based on how far apart two tokens are.

```mermaid
flowchart LR
Dist[Relative distance] --> Linear[Linear bias]
Linear --> Attention[Attention logits]
```

This is simpler than learned biases and can extrapolate better to longer sequences.

---

## RoPE: Rotary Position Embeddings

Most modern LLMs use a method called **RoPE**, short for **Rotary Position Embeddings**.

The core idea is to rotate query and key vectors by angles that depend on position.

```mermaid
flowchart LR
Q[Query at position m] --> RotQ[Rotate by angle based on m]
K[Key at position n] --> RotK[Rotate by angle based on n]
RotQ --> Dot[Dot product]
RotK --> Dot
Dot --> Rel[Result depends on relative position]
```

---

### 2D rotation intuition

A vector can be rotated in 2D space using a rotation matrix.

If:

```text
theta = rotation angle
```

then the 2D rotation matrix is:

```text
[ cos(theta)  -sin(theta) ]
[ sin(theta)   cos(theta) ]
```

If you multiply this matrix by a vector, you rotate that vector by the angle $\theta$.

---

### Why RoPE works

If the query is rotated by an angle based on position $m$ and the key is rotated by an angle based on position $n$, their dot product depends on the relative angle between them.

Roughly:

```text
(R_m Q)^T (R_n K) = Q^T R_{n-m} K
```

The key point is that the result depends on:

```text
n - m
```

which is the relative distance between the two positions.

This is desirable because attention should care about relative position, not just absolute position.

---

## RoPE in higher dimensions

Real models use vectors of dimension $d$, not just 2D vectors.

RoPE extends the 2D idea by applying rotations to pairs of dimensions.

Each pair has a fixed rotation frequency, often related to:

```text
theta_i = 1 / 10000^(2i / d)
```

This is similar in spirit to the sinusoidal embedding frequencies.

---

## Comparison of position methods

| Method | Position information added where? | Learned? | Main idea |
|---|---|---|---|
| Learned position embeddings | Input embeddings | Yes | Learn one embedding per position |
| Sinusoidal embeddings | Input embeddings | No | Sine/cosine formula with relative-distance property |
| T5 relative bias | Attention logits | Yes | Learned bias by relative distance |
| ALiBi | Attention logits | No | Deterministic linear distance bias |
| RoPE | Queries and keys | No | Rotate Q/K so dot product depends on relative position |

---

## Key takeaway

The original Transformer needed position information because self-attention is order-agnostic.

Modern models often encode position directly in attention.

**RoPE is especially important because it is widely used in modern LLMs.**

---

[Previous: Recap](01-Recap-Transformers.md) | [Next: Layer Normalization](03-Layer-Normalization.md) | [Home](Home.md)