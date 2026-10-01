# 3. Layer Normalization

Normalization helps keep activations in a reasonable range during training.

Without normalization, activations can become very large or very small, which can make optimization harder.

---

## Why normalize?

In deep networks, activations can vary a lot across layers.

This can cause:

- Slower convergence
- Training instability
- Sensitivity to initialization
- Harder weight learning

The phenomenon is related to **internal covariate shift**: the distribution of activations changes as earlier layers are updated.

Normalization helps bring activations into a more stable range.

---

## LayerNorm formula

Given an input vector $x$, LayerNorm computes the mean and standard deviation across the feature dimension.

$$
\text{LayerNorm}(x) =
\gamma \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta
$$

Where:

- $\mu$ = mean of $x$
- $\sigma^2$ = variance of $x$
- $\epsilon$ = small constant for numerical stability
- $\gamma$ = learned scaling factor
- $\beta$ = learned shift factor

---

## Original Transformer: post-norm

The original Transformer paper used a **post-norm** structure.

The residual connection is added first, then normalization is applied.

```mermaid
flowchart LR
X[Input] --> Sub[Sublayer]
X --> Add[Add]
Sub --> Add
Add --> Norm[LayerNorm]
Norm --> Out[Output]
```

This is called **post-norm** because normalization happens after the sublayer and residual addition.

---

## Modern Transformer: pre-norm

Modern architectures often use **pre-norm**.

Here, normalization is applied before the sublayer.

```mermaid
flowchart LR
X[Input] --> Norm[LayerNorm]
X --> Add[Add]
Norm --> Sub[Sublayer]
Sub --> Add
Add --> Out[Output]
```

This is called **pre-norm** because normalization happens before the sublayer.

---

## Post-norm vs pre-norm

| Aspect | Post-norm | Pre-norm |
|---|---|---|
| Normalization location | After sublayer + residual | Before sublayer |
| Original Transformer | Yes | No |
| Modern models | Less common | More common |
| Training stability | Can be harder | Often more stable |
| Typical modern use | Older architectures | Modern LLMs |

---

## RMSNorm: Root Mean Square Normalization

Many modern models replace LayerNorm with **RMSNorm**.

LayerNorm uses:

```text
mean
variance
scale
shift
```

RMSNorm simplifies this by normalizing using the root mean square of the input.

---

## RMSNorm formula

$$
\text{RMSNorm}(x) =
\gamma \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
$$

In words:

1. Compute the root mean square of the vector.
2. Divide the vector by this value.
3. Scale by a learned vector $\gamma$.

Compared to LayerNorm, RMSNorm usually does not include a learned shift term $\beta$.

---

## Why RMSNorm?

RMSNorm has fewer parameters and is often faster.

Empirically, it can give comparable training behavior to LayerNorm in many Transformer models.

---

## LayerNorm vs BatchNorm

LayerNorm normalizes across feature dimensions for a single example.

BatchNorm normalizes across the batch dimension for each feature.

| Aspect | LayerNorm | BatchNorm |
|---|---|---|
| Normalization across | Features of one example | Batch for each feature |
| Depends on batch? | No | Yes |
| Common in Transformers | Yes | Less common |
| Training/inference behavior | Stable | Can differ due to batch statistics |

Transformers usually prefer LayerNorm or RMSNorm because:

- They do not depend on the batch.
- They work well with variable sequence lengths.
- They are simpler for decoder-only language models.

---

## Key takeaway

Normalization improves training stability.

The original Transformer used post-norm LayerNorm.

Modern models often use:

- **Pre-norm** instead of post-norm
- **RMSNorm** instead of LayerNorm

---

[Previous: Position Embeddings](02-Position-Embeddings.md) | [Next: Sparse Attention](04-Sparse-Attention.md) | [Home](Home.md)
