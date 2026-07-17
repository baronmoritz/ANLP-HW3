# Tiny Retrieval-Oriented Embedding Model

A small contrastive retrieval model that learns to rank the relevant document above the irrelevant ones for a query.
It uses a mean-pooled trainable word-embedding encoder and a contrastive hinge loss over cosine similarity. Everything runs on a laptop CPU, no large pre-trained models and no downloads.

## Pipeline

1. Load the document collection and the training triplets `(query, positive, negative)`.
2. Encode text with a small trainable encoder (mean-pooled embeddings, cosine-normalized).
3. Evaluate retrieval before training (Recall@1, Recall@3, MRR).
4. Train with the hinge objective so positives outscore negatives by a margin.
5. Evaluate again and save the model to `outputs/tiny_retriever.pt`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run all commands from this folder.

Objective tests:

```bash
python -m unittest tests/test_objective.py
```

Train (main run):

```bash
python -m src.train --epochs 50 --margin 0.2 --seed 13
```

Retrieve with the trained model:

```bash
python -m src.retrieve "Which Luna has rabbit food and a yellow collar?" --top-k 5
```

Experiment (vary one parameter), for example a larger margin or the bag-of-words model:

```bash
python -m src.train --epochs 50 --margin 0.5 --seed 13
python -m src.train --model bow --epochs 20 --seed 13
```

## Report

### 1. Main run command

```bash
python -m src.train --epochs 50 --margin 0.2 --seed 13
```

`mean` encoder, 24 documents, 24 training triplets, vocabulary size 253, CPU.
The training loss reaches 0.0 by epoch 20 (every positive already beats every negative by the margin).

### 2. Retrieval metrics before and after training

| Run             | Split | Recall@1 | Recall@3 |   MRR |
|-----------------|-------|---------:|---------:|------:|
| Before training | test  |    0.750 |    0.875 | 0.828 |
| After training  | test  |    0.875 |    1.000 | 0.917 |
| Before training | dev   |    0.875 |    1.000 | 0.938 |
| After training  | dev   |    0.875 |    1.000 | 0.938 |

Training clearly helps the test split: Recall@3 goes to 1.0 and MRR rises from 0.828 to 0.917.
The biggest single gain is test query T05 (Juniper adoption date), which moves from rank 8 to rank 1.
The dev split was already saturated, so it does not change.

### 3. What the objective does

`retrieval_hinge_loss` in `src/objective.py` computes, per training example:

```
max(0, margin + cosine(query, negative) - cosine(query, positive))
```

and averages it over the batch.
The loss is zero once the positive document scores at least `margin` higher than the negative one.
Otherwise the gradient pulls the query and its positive document closer and pushes the negative away.
During training every non-positive document in the corpus is used as a negative for each query,
so the model learns to rank the gold document above all 23 others, not just above one sampled negative.

### 4. A query that works well

```
python -m src.retrieve "Which Luna has rabbit food and a yellow collar?" --top-k 3

1. D09 score=0.741  Luna at the Riverside shelter must eat rabbit-based food ... yellow collar.
2. D10 score=0.534  Luna at the Northside shelter eats standard chicken-based food ... green collar.
3. D11 score=0.449  Juniper was scheduled for the 2026-05-02 adoption event ...
```

The gold document D09 is retrieved first with a clear margin over D10, the confusing second Luna
(chicken food, green collar).
This is the hard-negative case the training is meant to separate, and it separates it correctly.

### 5. A query that fails or is uncertain

```
python -m src.retrieve "How do I renew my library membership card?" --top-k 3

1. D02 score=0.526  The South Library has group study rooms for walk-in use ...
2. D01 score=0.429  The North Library has six quiet study rooms ...
3. D24 score=0.270  The Estonian language course is for complete beginners ...
```

No document in the collection is about renewing a membership card, so there is no correct
answer to return. The model still reports the two library documents with a fairly confident
top score because they share the words "library" and "card"/"membership" lexically. This is
a **training-data / coverage** problem, not an objective or model-size problem: cosine
retrieval always returns a top-1, and the model was never given a way to say "not in the
collection." A real system would need a score threshold or a no-answer option.

### 6. Experiment observation

Controlled change of a single parameter, margin `0.2` -> `0.5`, everything else equal:

| Run                        | Split | Recall@1 | Recall@3 |   MRR |
|----------------------------|-------|---------:|---------:|------:|
| After training, margin 0.2 | test  |    0.875 |    1.000 | 0.917 |
| After training, margin 0.5 | test  |    0.875 |    1.000 | 0.938 |

A larger margin asks for a wider gap between positives and negatives and here nudges test
MRR slightly up (one query changes rank). The effect is small because the dataset is tiny and the loss
already reaches zero.

As a side note, the weighted bag-of-words model (`--model bow`) reaches Recall@1 = 1.0 both before
and after training. On this small, lexically clean collection a pure word-overlap retriever is already perfect,
so it is the dense `mean` encoder, not BoW, that actually benefits from the contrastive objective.
