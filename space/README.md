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
RTX Pro 6000 (Blackwell, sm_120) GPUs by [benchForge](https://github.com/D4vidHuang/benchForge)
— the sibling of [preCal](https://github.com/D4vidHuang/preCal).

This Space is **pure render**: at startup it loads
[`D4vidHuang/benchforge-leaderboard`](https://huggingface.co/datasets/D4vidHuang/benchforge-leaderboard)
and shows a models × benchmarks pass@1 table plus a detailed view with bootstrap 95%
CIs and the LiveCodeBench clean-window column. No evaluation runs here — all generation
(vLLM, bf16, greedy) and sandboxed scoring happen on DAIC; per-sample evidence lives in
[`D4vidHuang/benchforge-results`](https://huggingface.co/datasets/D4vidHuang/benchforge-results).

Benchmarks: **HumanEval+**, **MBPP+** (EvalPlus), **CRUXEval-I/-O** (Direct, 2-shot,
execution-scored), **LiveCodeBench** release_v6 (vendored official `codegen_metrics`,
with a contamination-controlled clean subset). Honest caveat: only LiveCodeBench (clean)
is contamination-free; the rest are comparison/regression numbers.
