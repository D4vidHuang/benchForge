# benchForge v1 — live results (TU Delft DAIC, RTX Pro 6000)

This run was executed on **idle TU Delft DAIC RTX Pro 6000 (Blackwell, sm_120)** GPUs and
published to the Hugging Face Hub. Generation: **vLLM 0.23** (stock `vllm/vllm-openai`
image, run from an apptainer sandbox), **bfloat16**, **greedy (temperature 0)**, pass@1.
Scoring: **EvalPlus 0.3.1** (HumanEval+/MBPP+), a self-contained execute-and-assert scorer
(CRUXEval-I/-O), and the **vendored official `lcb_runner` `codegen_metrics`** (LiveCodeBench
release_v6). Every aggregate carries a bootstrap-over-problems 95% CI.

- **Leaderboard:** https://huggingface.co/datasets/D4vidHuang/benchforge-leaderboard
- **Per-sample results:** https://huggingface.co/datasets/D4vidHuang/benchforge-results
- **Leaderboard Space:** https://huggingface.co/spaces/D4vidHuang/benchforge-leaderboard-space

## pass@1 (greedy, temp 0)

| Model | License (OSI) | HumanEval+ | MBPP+ | CRUXEval-I | CRUXEval-O | LiveCodeBench (full / clean) |
|---|---|---|---|---|---|---|
| Qwen3-Coder-30B-A3B-Instruct | apache-2.0 ✓ | **0.909** | 0.765 | 0.614 | **0.659** | **0.532** / — |
| Qwen2.5-Coder-32B-Instruct | apache-2.0 ✓ | 0.866 | **0.767** | **0.679** | 0.641 | 0.420 / 0.305 |
| Qwen2.5-Coder-14B-Instruct | apache-2.0 ✓ | 0.823 | 0.743 | 0.630 | 0.599 | 0.366 / 0.226 |
| Qwen2.5-Coder-7B-Instruct | apache-2.0 ✓ | 0.799 | 0.659 | 0.549 | 0.522 | 0.289 / 0.176 |
| DeepSeek-Coder-V2-Lite-Instruct | deepseek (non-OSI) | 0.756 | 0.693 | 0.404 | 0.449 | 0.255 / — |
| StarCoder2-15B-Instruct-v0.1 | BigCode-OpenRAIL-M (non-OSI) | 0.573 | 0.651 | N/A | N/A | N/A |

`benchmark` cells: HumanEval+/MBPP+ report the harder "plus" test sets. CRUXEval-I/-O are
input/output prediction (Direct, no-CoT, 2-shot) — comparable to the paper's *Direct* column.
LiveCodeBench (clean) = the contamination-controlled subset (problems with `contest_date` after
the model's training cutoff); Qwen3-Coder/DeepSeek were released after release_v6 ends, so they
have no clean window (—). 27 (model × benchmark) cells total.

## Honest caveats
- **Contamination:** HumanEval+/MBPP+/CRUXEval are almost certainly in pretraining corpora — treat
  them as **regression/comparison** numbers, not contamination-free. Only **LiveCodeBench (clean)**
  is a defensible contamination-free signal.
- **Non-determinism:** vLLM batched decoding is not bitwise-deterministic even at temp 0; the
  reproducible quantity is the **score** (with bootstrap CIs), not the exact tokens.
- **LCB empty extractions:** Qwen2.5-Coder-32B/30B-A3B had ~8–11% empty code extractions on LCB
  (truncation at 4096 tokens / missing fences) → counted as fails, so their LCB numbers are mildly
  conservative.
- **StarCoder2-15B-Instruct N/A on CRUX/LCB:** uniform-prompt incompatibility, **not** a capability
  result — its chat template rejects a system role (LCB) and it ignores the `[ANSWER]` completion
  format (CRUXEval). Excluded rather than published as misleading 0.00. Its HumanEval+/MBPP+ (which
  use a single-user-message prompt + EvalPlus's robust sanitizer) are valid.

## Reproduce
See [`daic/README.md`](daic/README.md) for the full pipeline (the real runners live in `daic/`;
the `benchforge/` package CLI is the design scaffold and its execution internals are still stubs).
