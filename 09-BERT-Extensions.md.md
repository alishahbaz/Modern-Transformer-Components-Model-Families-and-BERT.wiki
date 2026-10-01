# 9. BERT Extensions

BERT was extremely influential, but it had limitations.

Two important extensions are:

1. **DistilBERT**
2. **RoBERTa**

They address different problems:

- DistilBERT focuses on making BERT smaller and faster.
- RoBERTa focuses on improving BERT’s pretraining recipe.

---

## Overview

```mermaid
flowchart LR
BERT[BERT] --> DistilBERT[DistilBERT]
BERT --> RoBERTa[RoBERTa]
DistilBERT --> Smaller[Smaller / faster model]
RoBERTa --> Better[Better-trained model]
```

---

# DistilBERT

## Goal

DistilBERT aims to reduce the size and latency of BERT while retaining much of its performance.

---

## Model distillation

Distillation is a way to train a smaller **student model** to imitate a larger **teacher model**.

```mermaid
flowchart LR
Teacher[Teacher model] --> SoftDist[Output distribution]
Student[Student model] --> SoftStud[Output distribution]
SoftDist --> KL[KL divergence loss]
SoftStud --> KL
KL --> Train[Train student]
```

Instead of only learning hard labels, the student learns the teacher’s softened output distribution.

---

## Why use soft targets?

A model’s output distribution can contain useful information.

For example, if the teacher predicts:

```text
cat: 0.7
dog: 0.2
car: 0.1
```

The student can learn that `cat` and `dog` are more related than `cat` and `car`.

This is more informative than only learning the hard label:

```text
cat
```

---

## KL divergence

The student is trained to match the teacher’s distribution.

A common objective is KL divergence:

$$
D_{KL}(T \| S)
$$

In words:

> How bad is the student distribution $S$ if the true distribution is the teacher distribution $T$?

If the teacher distribution is a hard label, the loss reduces to the usual cross-entropy loss.

---

## DistilBERT architecture

DistilBERT is smaller than BERT.

One key change is reducing the number of encoder layers.

For example:

| Model | Layers |
|---|---:|
| BERT-base | 12 |
| DistilBERT | 6 |

This makes the model smaller and faster.

Distillation is used to preserve as much performance as possible after removing layers.

```mermaid
flowchart LR
FullBERT[Full BERT teacher] --> Smaller[Smaller student]
Smaller --> Distill[Distillation training]
Distill --> DistilBERT[DistilBERT]
```

---

## Why DistilBERT matters

DistilBERT shows that you can remove a substantial fraction of a model’s parameters and still retain strong performance.

This is important for:

- Deployment
- Latency
- Memory usage
- Cost
- Mobile or edge applications

---

# RoBERTa

## Goal

RoBERTa studies whether BERT’s pretraining recipe can be improved.

The main findings are:

- Removing Next Sentence Prediction did not significantly hurt performance.
- Dynamic masking helps.
- Training on more data helps.
- Training longer helps.

---

## Change 1: Remove Next Sentence Prediction

BERT used two pretraining objectives:

- MLM
- NSP

RoBERTa found that NSP can be removed with little or no performance loss.

```mermaid
flowchart LR
BERTObj[BERT: MLM + NSP] --> RoBERTaObj[RoBERTa: MLM only]
```

This simplifies the pretraining objective.

---

## Change 2: Dynamic masking

In BERT, the same masking pattern might be reused for the same piece of text.

RoBERTa changes the masked tokens across training epochs.

```mermaid
flowchart LR
Epoch1[Epoch 1] --> Mask1[Mask pattern 1]
Epoch2[Epoch 2] --> Mask2[Mask pattern 2]
Epoch3[Epoch 3] --> Mask3[Mask pattern 3]
```

This gives the model more variety.

---

## Change 3: More data

RoBERTa found that BERT was likely undertrained.

Training on a larger and more diverse corpus improved performance.

```mermaid
flowchart LR
SmallData[Small corpus] --> Undertrained[Undertrained model]
BigData[Large diverse corpus] --> Better[Better pretrained model]
```

---

## Change 4: Longer training

RoBERTa trained for longer than the original BERT recipe.

This allowed the model to converge better.

```mermaid
flowchart LR
Short[Short training] --> Less[Less saturated performance]
Long[Longer training] --> More[Improved benchmark performance]
```

---

## Comparison: BERT vs DistilBERT vs RoBERTa

| Model | Main idea | Effect |
|---|---|---|
| BERT | Original encoder-only Transformer with MLM + NSP | Strong baseline |
| DistilBERT | Distill a smaller model from BERT | Smaller and faster, retains much performance |
| RoBERTa | Improve pretraining: remove NSP, dynamic masking, more data | Better performance on benchmarks |

---

## Key takeaway

BERT introduced a powerful pretraining framework.

Later models improved it in two directions:

1. **Make it smaller and faster**: DistilBERT
2. **Make it better pretrained**: RoBERTa

Together, these extensions show that model architecture, training data, and training objectives all matter.

---

[Previous: BERT Finetuning](08-BERT-Finetuning.md) | [Home](Home.md)