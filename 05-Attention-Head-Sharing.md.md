# 5. Attention Head Sharing

In standard multi-head attention, every head has its own query, key, and value projection matrices.

Modern models sometimes share key and value projections across multiple heads to reduce memory, especially during decoding.

---

## Standard multi-head attention: MHA

In standard **Multi-Head Attention**, each head has its own:

- Query projection
- Key projection
- Value projection

```mermaid
flowchart LR
Q1[Head 1 Query] --> KV1[Head 1 Key/Value]
Q2[Head 2 Query] --> KV2[Head 2 Key/Value]
Q3[Head 3 Query] --> KV3[Head 3 Key/Value]
Q4[Head 4 Query] --> KV4[Head 4 Key/Value]
```

This gives the model maximum expressiveness.

---

## Why share key/value projections?

During decoding, the model generates one token at a time.

For each new token, it must attend to all previous tokens.

The previous keys and values are usually stored in a **KV cache**.

If every head has its own key and value projections, the cache becomes larger.

Sharing key/value projections reduces the size of the cache.

```mermaid
flowchart LR
Decode[Decode new token] --> Cache[Read cached keys and values]
Cache --> Attend[Attend to previous tokens]
Attend --> Next[Predict next token]
```

This is especially important for long contexts and large models.

---

## Group Query Attention: GQA

In **Group Query Attention**, multiple query heads share a smaller number of key/value projection groups.

Suppose there are $h$ query heads and $g$ key/value groups, where:

```text
1 < g < h
```

Each group of query heads shares one key/value projection.

```mermaid
flowchart LR
subgraph GQA[Group Query Attention]
Q1[Query head 1] --> KVg1[Key/Value group 1]
Q2[Query head 2] --> KVg1
Q3[Query head 3] --> KVg2[Key/Value group 2]
Q4[Query head 4] --> KVg2
end
```

GQA is a middle ground between full MHA and full sharing.

---

## Multi-Query Attention: MQA

In **Multi-Query Attention**, all query heads share the same key/value projection.

This is the extreme case:

```text
g = 1
```

```mermaid
flowchart LR
subgraph MQA[Multi-Query Attention]
Q1[Query head 1] --> KVall[Shared Key/Value]
Q2[Query head 2] --> KVall
Q3[Query head 3] --> KVall
Q4[Query head 4] --> KVall
end
```

MQA reduces memory the most, but it may reduce expressiveness compared to MHA or GQA.

---

## Comparison

| Method | Number of key/value projections | Memory efficiency | Expressiveness |
|---|---:|---:|---:|
| MHA | One per head | Lower | Highest |
| GQA | Shared by groups | Medium | High |
| MQA | One shared for all heads | Highest | Lower |

Let:

- $h$ = number of heads
- $g$ = number of key/value groups

Then:

| Method | Relation |
|---|---|
| MHA | $g = h$ |
| GQA | $1 < g < h$ |
| MQA | $g = 1$ |

---

## Why keep queries separate?

Queries often represent the current token’s “question.”

It can be useful for different heads to ask different questions.

Keys and values, on the other hand, are used repeatedly during decoding.

Sharing them reduces memory while preserving some diversity in queries.

---

## Where is this used?

This is especially relevant for **decoder-only masked self-attention**, which is the core attention mechanism in modern LLMs.

The idea can also apply to other attention layers, but its biggest motivation is decoding efficiency.

---

## Key takeaway

Standard multi-head attention gives each head its own key/value projections.

Modern models often share key/value projections to reduce decoding memory.

- **MHA**: no sharing
- **GQA**: group sharing
- **MQA**: full sharing

GQA is commonly used in many modern LLMs.

---

[Previous: Sparse Attention](04-Sparse-Attention.md) | [Next: Transformer-Based Models](06-Transformer-Based-Models.md) | [Home](Home.md)