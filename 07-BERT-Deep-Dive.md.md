# 7. BERT Deep Dive

BERT stands for:

**Bidirectional Encoder Representations from Transformers**

BERT is an encoder-only Transformer model.

It is designed to produce rich contextual representations of text, especially for classification-like tasks.

---

## What does each word mean?

| Word | Meaning |
|---|---|
| Bidirectional | Tokens can attend to both left and right context |
| Encoder | Uses the Transformer encoder stack |
| Representations | Learns contextual vector representations for tokens |
| from Transformers | Based on the Transformer architecture |

---

## Why is BERT bidirectional?

In an encoder, self-attention is not causal.

That means each token can attend to all other tokens in the sequence.

```mermaid
flowchart LR
A[Token A] --> B[Token B]
B --> A
A --> C[Token C]
C --> A
B --> C
C --> B
```

In a decoder-only model, a causal mask prevents tokens from attending to future tokens.

BERT has no such causal mask, so it can learn bidirectional context.

---

## BERT input format

BERT uses special structural tokens.

| Token | Meaning |
|---|---|
| `[CLS]` | Classification token. Often used as the whole-sequence representation. |
| `[SEP]` | Separator token. Used to separate segments or sentences. |
| `[PAD]` | Padding token. Used to make all sequences the same length in a batch. |
| `[MASK]` | Mask token. Used in masked language modeling. |

For a single sentence:

```text
[CLS] a cute teddy bear is reading [SEP] [PAD] [PAD]
```

For two sentences:

```text
[CLS] Sentence A [SEP] Sentence B [SEP]
```

---

## Tokenizer: WordPiece

BERT uses **WordPiece** tokenization.

WordPiece learns subword pieces by merging smaller pieces into larger pieces based on the training data.

Example:

```text
"unhappy"
```

may become:

```text
un ##happy
```

The exact pieces depend on the learned vocabulary.

Typical vocabulary sizes are on the order of:

```text
10,000 to 100,000
```

---

## BERT input embeddings

BERT adds three kinds of embeddings:

1. Token embedding
2. Position embedding
3. Segment embedding

```mermaid
flowchart LR
T[Token embedding] --> Sum[Add]
P[Position embedding] --> Sum
S[Segment embedding] --> Sum
Sum --> Input[Final input embedding]
```

---

### Token embedding

Each token has a learned embedding vector.

---

### Position embedding

BERT adds position embeddings so the model knows token order.

These can be learned or formula-based.

---

### Segment embedding

Segment embeddings distinguish which sentence a token belongs to.

For two-sentence inputs:

```text
[CLS] Sentence A [SEP] Sentence B [SEP]
```

Segment A is added to tokens in the first sentence.

Segment B is added to tokens in the second sentence.

```mermaid
flowchart LR
A[Tokens in sentence A] --> SegA[Segment A embedding]
B[Tokens in sentence B] --> SegB[Segment B embedding]
SegA --> Final[Input embedding]
SegB --> Final
```

All tokens in the same segment share the same segment embedding.

Segment embeddings were introduced to help with Next Sentence Prediction.

---

## BERT architecture

BERT uses a stack of Transformer encoder layers.

Each encoder layer contains:

- Self-attention
- Add & normalize
- Feed-forward network
- Add & normalize

```mermaid
flowchart TD
Input[Input embeddings] --> Enc[Transformer encoder stack]
Enc --> CLS[CLS token representation]
Enc --> Tokens[Token representations]
CLS --> TaskHead[Task-specific head]
```

---

## Pretraining objectives

BERT is pretrained with two objectives:

1. **MLM**: Masked Language Model
2. **NSP**: Next Sentence Prediction

```mermaid
flowchart LR
Text[Unlabeled text] --> MLM[Masked Language Model]
Text --> NSP[Next Sentence Prediction]
MLM --> Pretrained[Pretrained BERT]
NSP --> Pretrained
```

---

## MLM: Masked Language Model

In MLM, some tokens are masked and the model must predict them.

Example:

```text
Input:   [CLS] a [MASK] teddy bear is reading [SEP]
Target:  cute
```

Because BERT is bidirectional, the model can use both left and right context:

```text
a [MASK] teddy bear
```

The word `teddy bear` helps the model infer that `[MASK]` should be `cute`.

---

### MLM masking strategy

The original BERT paper selected tokens for masking and then applied this strategy:

| Percentage | Operation |
|---:|---|
| 80% | Replace with `[MASK]` |
| 10% | Keep the original token |
| 10% | Replace with a random token |

This prevents the model from simply learning that every `[MASK]` means the same thing.

---

## NSP: Next Sentence Prediction

NSP teaches the model whether two sentences are consecutive.

Given two sentences:

```text
Sentence A
Sentence B
```

The model predicts:

- Is B the true next sentence after A?
- Or was B randomly chosen?

Half the time, the pair is in the correct order.

Half the time, the second sentence is randomly chosen.

```mermaid
flowchart LR
Pair[Sentence A + Sentence B] --> CLS[CLS embedding]
CLS --> Classifier[Is B after A?]
Classifier --> Yes[Yes]
Classifier --> No[No]
```

NSP is a classification task on top of the `[CLS]` token.

---

## BERT notation mapping

The BERT paper uses slightly different notation than the original Transformer paper.

| Original Transformer | BERT paper | Meaning |
|---|---|---|
| $n$ | $L$ | Sequence length |
| $d_{model}$ | $H$ | Hidden/embedding dimension |
| $h$ | $A$ | Number of attention heads |

For example, BERT-base may use approximately:

| Hyperparameter | Approximate value |
|---|---:|
| Sequence length $L$ | 512 |
| Hidden dimension $H$ | 768 |
| Attention heads $A$ | 12 |
| Layers | 12 |
| Parameters | about 110 million |

---

## Example: BERT processing a sentence

Input:

```text
a cute teddy bear is reading
```

Step 1: lowercase

```text
a cute teddy bear is reading
```

Step 2: WordPiece tokenization

Example:

```text
a cute teddy bear is read ##ing
```

Step 3: add special tokens

```text
[CLS] a cute teddy bear is read ##ing [SEP]
```

Step 4: add embeddings

Each token gets:

```text
token embedding
+ position embedding
+ segment embedding
```

Step 5: pass through encoder

```mermaid
flowchart LR
Emb[Final input embeddings] --> Encoder[BERT encoder]
Encoder --> CLSOut[CLS output]
Encoder --> TokenOuts[Token outputs]
```

For classification, we usually use the final `[CLS]` representation.

---

## Why use the CLS token?

The `[CLS]` token goes through the same self-attention mechanism as the other tokens.

Because attention mixes information, the final `[CLS]` representation can carry information from the whole sequence.

```mermaid
flowchart LR
CLS[CLS token] --> Attn[Self-attention with all tokens]
All[All other tokens] --> Attn
Attn --> FinalCLS[Final CLS representation]
FinalCLS --> Classify[Classification head]
```

This makes it useful for sequence-level classification.

---

## When do we use token-level outputs?

For some tasks, we do not use only the `[CLS]` token.

For example, in question answering, we may need to find:

- The start token of the answer
- The end token of the answer

In that case, we apply task-specific heads to each token representation.

```mermaid
flowchart LR
Tokens[All token representations] --> StartHead[Start span head]
Tokens --> EndHead[End span head]
StartHead --> Start[Predict start]
EndHead --> End[Predict end]
```

---

## Limitations of BERT

BERT is powerful, but it has limitations:

| Limitation | Explanation |
|---|---|
| No generation | Encoder-only models are not naturally suited for text generation. |
| Fixed context length | Original BERT used a relatively short context, often 512 tokens. |
| Two-stage process | Requires pretraining and then finetuning. |
| Two pretraining objectives | MLM and NSP may be more complex than necessary. |
| Latency | BERT-base still has over 100 million parameters. |

---

## Key takeaway

BERT takes the Transformer encoder and adds:

- Special tokens
- Segment embeddings
- WordPiece tokenization
- MLM pretraining
- NSP pretraining

Its bidirectional encoder produces strong contextual representations that are useful for classification and other token/sequence-level tasks.

---

[Previous: Transformer-Based Models](06-Transformer-Based-Models.md) | [Next: BERT Finetuning](08-BERT-Finetuning.md) | [Home](Home.md)