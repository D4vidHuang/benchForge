---
title: benchForge Leaderboard
emoji: 🔩
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: apache-2.0
datasets:
  - D4vidHuang/benchforge-leaderboard
  - D4vidHuang/benchforge-results
---

# benchForge Leaderboard

A reproducible code/LLM evaluation leaderboard, forged on **idle** TU Delft DAIC
RTX Pro 6000 (Blackwell, sm_120) GPUs by [**benchForge**](https://github.com/D4vidHuang/benchForge)
— the sibling of [preCal](https://github.com/D4vidHuang/preCal).

This Space is **pure render**: at startup it `load_dataset()`s the aggregate
dataset [`D4vidHuang/benchforge-leaderboard`](https://huggingface.co/datasets/D4vidHuang/benchforge-leaderboard)
into a DataFrame and shows it through the maintained `gradio_leaderboard`
component (free search / filter / column-select). It runs **no** evaluation — all
generation + sandboxed scoring happens on DAIC, and the per-sample evidence lives
in [`D4vidHuang/benchforge-results`](https://huggingface.co/datasets/D4vidHuang/benchforge-results).

## What the numbers mean (read this before comparing)

- **Headline = greedy (temperature 0.0) pass@1** across the whole model × benchmark
  matrix. `pass@k` (k ∈ {5,10}) appears only for the sampled subset and only when
  `n_samples ≥ k`, computed with the **unbiased Chen et al. (2021)** estimator.
- Every aggregate carries a **bootstrap-over-problems 95% CI**. Those intervals are
  not decoration: vLLM batched decoding is **not** bitwise-deterministic even at
  temperature 0, so the reproducible quantity is the **score** (with quantified
  variance), not the exact tokens.
- **Contamination labels** are honest. Only **LiveCodeBench** (pinned `release_v6`,
  date-windowed per model training cutoff) is reported as a defensibly clean signal.
  HumanEval+, MBPP+, and CRUXEval are almost certainly in pretraining corpora and are
  labelled **regression/comparison-only**.
- **Licenses** are per model. The dataset license covers benchForge's **own** artifacts
  only; non-OSI model outputs are tagged and segregated.

Full method + every locked decision: the repo's `DESIGN.md`.
