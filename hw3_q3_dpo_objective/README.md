# DPO Objective

A small implementation of the Direct Preference Optimization (DPO) loss.
DPO trains a policy directly from preference pairs (prompt, chosen response, rejected response)
instead of first fitting a scalar reward model and running RL.
The only implemented part is the loss itself and the toy dataset already contains precomputed log probabilities,
so everything runs on a laptop CPU with numpy alone.

## The objective

For each preference pair the loss is

```
L = -log sigmoid( beta * [ (policy_chosen - policy_rejected) - (ref_chosen - ref_rejected) ] )
```

where the terms are log probabilities of the chosen and rejected responses under the current
policy and a fixed reference policy. The inner bracket is the DPO logit `z`. The loss is computed stably as
`-log(sigmoid(z)) = log(1 + exp(-z)) = np.logaddexp(0, -z)`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run from this folder. Use `python -m pytest` so the `src` package is on the import path:

```bash
python -m pytest -q
python run_experiment.py --data data/toy_preferences.jsonl --beta 0.5
```

## Report

### 1. Tests

```
$ python -m pytest -q
........                                                                 [100%]
8 passed in 0.12s
```

### 2. Toy experiment

```
$ python run_experiment.py --data data/toy_preferences.jsonl --beta 0.5
Loaded 12 preference pairs
beta: 0.5
mean DPO loss: 0.6371
preference accuracy from DPO logits: 0.583

Per-example diagnostics:
ex01: logit= 0.350, loss= 0.533, prompt=Explain why RLHF can be unstable.
ex02: logit= 0.250, loss= 0.576, prompt=What is Direct Preference Optimization?
ex03: logit=-0.050, loss= 0.718, prompt=Summarize the main advantage of pairwise preference training.
ex04: logit= 0.400, loss= 0.513, prompt=Why keep a reference policy in DPO?
ex05: logit= 0.300, loss= 0.554, prompt=What does beta control in DPO?
ex06: logit=-0.075, loss= 0.731, prompt=Define a chosen response in preference data.
ex07: logit= 0.300, loss= 0.554, prompt=Explain why scalar reward RL can be difficult for language models.
ex08: logit=-0.150, loss= 0.771, prompt=What is a rejected response?
ex09: logit= 0.350, loss= 0.533, prompt=Why might DPO be easier to implement than PPO-based RLHF?
ex10: logit=-0.125, loss= 0.758, prompt=What is the intuition behind the DPO objective?
ex11: logit=-0.250, loss= 0.826, prompt=What does a negative DPO margin suggest?
ex12: logit= 0.250, loss= 0.576, prompt=How does DPO use preference pairs?
```

7 of 12 pairs have a positive logit, so preference accuracy is 7/12 = 0.583.
The mean loss 0.637 sits just below `log 2 = 0.693` (the loss at logit 0),
which fits a set of pairs that is only slightly better than a coin flip.

### 3. Answers

**What does a positive DPO logit mean?**
The current policy prefers the chosen response over the rejected one more than the
reference policy does. The pair already points in the desired direction, so its loss is
below 0.693 and it would only produce a small update.

**Why does DPO compare the current policy against a reference policy?**
It optimizes the change in preference relative to a fixed baseline, not the absolute log probabilities.
Subtracting the reference log-ratio cancels out what the base model already liked and keeps the policy from drifting arbitrarily far from it.
This reference term is what lets DPO replace the separate reward model plus RL step with one
classification-style loss.

**What does `beta` control?**
It scales the logit, so it controls how sharply the loss reacts to the policy-vs-reference log-ratio difference.
A larger `beta` turns the same log-ratio gap into a larger logit and a steeper penalty, which keeps the
policy closer to the reference.
A smaller `beta` allows more deviation before the loss grows.
It acts like an inverse temperature on the preference signal.

**A low-loss and a high-loss example.**
`ex04` has the lowest loss (0.513) with logit +0.400: the policy already favors the chosen answer well beyond
the reference, so the objective is nearly satisfied.
`ex11` has the highest loss (0.826) with logit -0.250: the policy still favors the rejected answer more than
the reference does, so the objective is violated and this pair would drive the largest gradient in real training. The difference is entirely the sign and size of the logit: higher logit means lower loss.
