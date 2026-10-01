# 6. Transformer-Based Models

The original Transformer had both an encoder and a decoder.

Since then, the Transformer ecosystem has split into three major families:

1. Encoder-decoder models
2. Encoder-only models
3. Decoder-only models

---

## Family overview

```mermaid
flowchart LR
Original[Original Transformer 2017] --> ED[Encoder-Decoder]
Original --> EO[Encoder-Only]
Original --> DO[Decoder-Only]

ED --> T5[T5 / mT5 / ByT5]
EO --> BERT[BERT / DistilBERT / RoBERTa]
DO --> LLM[Modern LLMs / chat models]
```

---

## Encoder-decoder models

Encoder-decoder models use both:

- An encoder
- A decoder

They are useful for sequence-to-sequence tasks such as:

- Machine translation
- Summarization
- Text-to-text generation

---

## T5

T5 stands for **Text-to-Text Transfer Transformer**.

The T5 family includes:

| Model | Meaning / idea |
|---|---|
| T5 | Original Text-to-Text Transfer Transformer |
| mT5 | Multilingual T5 |
| ByT5 | Byte-level T5 |

---

## T5 training objective: span corruption

The original Transformer used next-token prediction.

T5 uses a **span corruption** objective.

Instead of predicting the next token, T5 corrupts spans of text and asks the model to reconstruct them.

Example:

```text
Original: My teddy bear is cute and reading.
Corrupted: My [MASK_SPAN] bear is [MASK_SPAN] reading.
```

The decoder must reconstruct the missing spans.

Special tokens called **sentinel tokens** can mark different corrupted spans.

```mermaid
flowchart LR
Input[Input with corrupted spans] --> Enc[Encoder]
Enc --> Dec[Decoder]
Dec --> Output[Reconstructed spans]
```

This is a text-to-text formulation: every task becomes an input/output text problem.

---

## ByT5

ByT5 operates at the byte level instead of using a large token vocabulary.

A byte has 8 bits, so the vocabulary size is:

```text
2^8 = 256
```

This avoids many of the complexities of tokenization.

---

## Encoder-only models

Encoder-only models remove the decoder.

They are especially good for tasks where you need a rich representation of the input, such as:

- Sentiment classification
- Token classification
- Named entity recognition
- Question answering
- Semantic similarity

The main model in this family is **BERT**.

```mermaid
flowchart LR
Input[Input text] --> Enc[Encoder]
Enc --> Rep[Contextual representation]
Rep --> Task[Task-specific head]
```

Encoder-only models are not typically used for generation because they do not have a decoder.

---

## Decoder-only models

Decoder-only models remove the encoder.

Each decoder layer usually contains:

- Masked self-attention
- Feed-forward network

The decoder uses a causal mask so that each token can only attend to previous tokens and itself.

```mermaid
flowchart LR
Input[Input tokens] --> MaskedSelf[Masked self-attention]
MaskedSelf --> FFN[Feed-forward network]
FFN --> Output[Predict next token]
```

Decoder-only models are trained on **next-token prediction**:

```text
Given: "The cat sat on the"
Predict: "mat"
```

This objective is simple, scalable, and highly aligned with chat and generation tasks.

Modern LLMs are mostly decoder-only models.

---

## Comparison of model families

| Family | Main component | Typical objective | Typical use |
|---|---|---|---|
| Encoder-decoder | Encoder + decoder | Span corruption, sequence-to-sequence | Translation, summarization, text-to-text |
| Encoder-only | Encoder only | Masked language modeling, next sentence prediction | Classification, representation learning |
| Decoder-only | Decoder only | Next-token prediction | Generation, chat, assistants |

---

## Why decoder-only became dominant

Decoder-only models became popular because:

- The training objective is simple: predict the next token.
- The architecture is easy to scale.
- The task generalizes well to many downstream applications.
- The causal masking matches autoregressive generation.
- Modern LLMs are mainly useful as generative systems.

---

## Key takeaway

All modern Transformer-based models descend from the original 2017 architecture.

The big architectural choice is:

- Use encoder-decoder
- Use encoder-only
- Use decoder-only

BERT is the key encoder-only model discussed in the rest of this wiki.

---

[Previous: Attention Head Sharing](05-Attention-Head-Sharing.md) | [Next: BERT Deep Dive](07-BERT-Deep-Dive.md) | [Home](Home.md)