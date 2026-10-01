# 8. BERT Finetuning

BERT is usually used in two stages:

1. **Pretraining**
2. **Finetuning**

Pretraining learns general language representations.

Finetuning adapts those representations to a specific task.

---

## Two-stage workflow

```mermaid
flowchart LR
Stage1[Stage 1: Pretrain BERT] --> Weights[Pretrained BERT weights]
Stage2[Stage 2: Finetune on task] --> TaskModel[Task-specific model]
Weights --> Stage2
```

---

## Pretraining stage

During pretraining, BERT learns from large amounts of unlabeled text using:

- Masked Language Model
- Next Sentence Prediction

The goal is to learn general-purpose contextual embeddings.

---

## Finetuning stage

During finetuning, we take the pretrained BERT model and add a task-specific head.

Depending on the task:

- We may freeze most or all BERT weights.
- We may train only the task head.
- We may finetune the whole model with a small learning rate.

```mermaid
flowchart LR
Pretrained[Pretrained BERT] --> Freeze[Freeze or update weights]
Freeze --> Head[Task head]
Head --> Task[Downstream task]
```

---

## Sequence classification example

For tasks like sentiment analysis, we often use the `[CLS]` token.

Example:

```text
[CLS] a cute teddy bear is reading [SEP]
```

The model predicts:

```text
positive
negative
```

```mermaid
flowchart LR
CLS[Final CLS embedding] --> Linear[Linear classifier]
Linear --> Pos[Positive]
Linear --> Neg[Negative]
```

The linear layer maps the `[CLS]` representation to task logits.

---

## Why the CLS token works for classification

The `[CLS]` token attends to the rest of the sequence during self-attention.

After many encoder layers, its representation has been influenced by the whole input.

So it can act as a whole-sentence summary vector.

```mermaid
flowchart LR
Tokens[Input tokens] --> Encoder[BERT encoder]
Encoder --> CLSVec[CLS vector]
CLSVec --> Classifier[Classifier]
```

---

## Token-level task example

For token-level tasks, we use each token’s final representation.

Example: question answering

Given a context and a question, the model predicts:

- Which token starts the answer
- Which token ends the answer

```mermaid
flowchart LR
Tokens[Token representations] --> Start[Start position head]
Tokens --> End[End position head]
Start --> SpanStart[Predict start]
End --> SpanEnd[Predict end]
```

This is different from sequence classification, where we mainly use the `[CLS]` token.

---

## Classification head

A simple classification head may be:

```text
BERT output embedding
→ Linear layer
→ Softmax
→ Class probabilities
```

For a binary task:

```mermaid
flowchart LR
Hidden[768-dimensional CLS vector] --> W[Linear projection]
W --> Logit0[Logit for class 0]
W --> Logit1[Logit for class 1]
Logit0 --> Soft[Softmax]
Logit1 --> Soft
Soft --> Prob[Probabilities]
```

For a small FFN head:

```text
BERT output
→ Dense hidden layer
→ Activation
→ Output layer
→ Class probabilities
```

---

## Freeze or train everything?

There are different finetuning strategies.

| Strategy | What is trained | When it may be useful |
|---|---|---|
| Freeze BERT, train head only | Task head | Very little labeled data |
| Finetune BERT with small learning rate | BERT + task head | Task is close to pretraining distribution |
| Train everything aggressively | Full model | More data, need task-specific adaptation |

The choice depends on:

- How much labeled data you have
- How different the task is from the pretraining task
- Available compute
- Desired final accuracy

---

## Common finetuning tasks

| Task | Typical head |
|---|---|
| Sentiment analysis | Linear head on `[CLS]` |
| Topic classification | Linear head on `[CLS]` |
| Named entity recognition | Token-level head |
| Question answering | Start/end span heads |
| Token classification | Token-level head |
| Sentence similarity | Pooled representation or `[CLS]` |

---

## Key takeaway

BERT is pretrained once on general text.

Then it is finetuned for a specific task by adding a task head.

For sequence classification, the `[CLS]` token is commonly used.

For token-level tasks, individual token representations are used.

---

[Previous: BERT Deep Dive](07-BERT-Deep-Dive.md) | [Next: BERT Extensions](09-BERT-Extensions.md) | [Home](Home.md)
