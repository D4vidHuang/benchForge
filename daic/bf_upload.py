#!/usr/bin/env python3
"""Build the benchForge results dataset + leaderboard from DAIC run outputs and
publish both to the Hugging Face Hub (D4vidHuang). Runs on the Mac with the local
HF login; the token never touches the cluster.

Input: a local --staging dir populated by bf_pull.sh with
   staging/<model_slug>/<benchmark>/{evaluate.out, samples_eval_results.json, benchforge_samples.jsonl}

Outputs (uploaded as PUBLIC datasets):
   D4vidHuang/benchforge-results      per-sample Parquet, Hive benchmark=<b>/model=<slug>/
   D4vidHuang/benchforge-leaderboard  one aggregate row per (model, benchmark) + bootstrap CI
"""
from __future__ import annotations
import argparse, json, os, re, sys, glob
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from benchforge.metrics import bootstrap_ci  # noqa: E402

import pandas as pd  # noqa: E402

NAMESPACE = "D4vidHuang"
RESULTS_REPO = f"{NAMESPACE}/benchforge-results"
LEADERBOARD_REPO = f"{NAMESPACE}/benchforge-leaderboard"
LICENSE = {  # per-model hub license (all v1 core = apache-2.0)
    "Qwen/Qwen2.5-Coder-7B-Instruct": "apache-2.0",
    "Qwen/Qwen2.5-Coder-14B-Instruct": "apache-2.0",
    "Qwen/Qwen2.5-Coder-32B-Instruct": "apache-2.0",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": "apache-2.0",
}

def parse_pass1(evaluate_out: str):
    """Return (base, plus) pass@1 from evalplus evaluate stdout."""
    vals = [float(x) for x in re.findall(r"pass@1:\s*([0-9.]+)", evaluate_out)]
    base = vals[0] if len(vals) >= 1 else None
    plus = vals[1] if len(vals) >= 2 else base
    return base, plus

def per_task_status(eval_results: dict):
    """task_id -> (base_pass:bool, plus_pass:bool) from samples_eval_results.json."""
    out = {}
    e = eval_results.get("eval", eval_results)
    for tid, attempts in e.items():
        a = attempts[0] if isinstance(attempts, list) and attempts else attempts
        out[tid] = (a.get("base_status") == "pass", a.get("plus_status") == "pass")
    return out

def load_cell(cell_dir: Path):
    ev = (cell_dir / "evaluate.out")
    res = (cell_dir / "samples_eval_results.json")
    samp = (cell_dir / "benchforge_samples.jsonl")
    if not (ev.exists() and res.exists() and samp.exists()):
        return None
    base, plus = parse_pass1(ev.read_text(errors="ignore"))
    status = per_task_status(json.loads(res.read_text()))
    rows = [json.loads(l) for l in samp.read_text().splitlines() if l.strip()]
    if not rows or base is None:
        return None
    return base, plus, status, rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", required=True)
    ap.add_argument("--out", default=str(REPO / ".daic" / "publish"))
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    staging = Path(args.staging)
    out = Path(args.out); (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "leaderboard").mkdir(parents=True, exist_ok=True)

    lb_rows = []
    n_cells = 0
    for cell_dir in sorted(staging.glob("*/*")):
        if not cell_dir.is_dir():
            continue
        slug = cell_dir.parent.name
        bench = cell_dir.name
        model_id = slug.replace("_", "/", 1)  # Org_Model -> Org/Model (first underscore)
        loaded = load_cell(cell_dir)
        if loaded is None:
            print(f"  skip {slug}/{bench} (incomplete)"); continue
        base, plus, status, rows = loaded
        n_cells += 1

        # per-sample dataframe (results dataset)
        df = pd.DataFrame(rows)
        df["base_passed"] = df["task_id"].map(lambda t: status.get(t, (False, False))[0])
        df["plus_passed"] = df["task_id"].map(lambda t: status.get(t, (False, False))[1])
        df["model_id"] = model_id
        part = out / "results" / f"benchmark={bench}" / f"model={slug}"
        part.mkdir(parents=True, exist_ok=True)
        df.to_parquet(part / "part-0.parquet", index=False)

        # aggregate row (leaderboard) with bootstrap CI on the HumanEval+/MBPP+ ("plus") metric
        plus_vec = [1.0 if status.get(t, (False, False))[1] else 0.0 for t in sorted(status)]
        lo, hi = bootstrap_ci(plus_vec, iters=10000, seed=1234)
        lb_rows.append({
            "model_id": model_id, "benchmark": bench, "scenario": "default",
            "n_problems": len(status),
            "pass_at_1_base": round(base, 4), "pass_at_1_plus": round(plus, 4),
            "pass_at_1_plus_ci_low": round(lo, 4), "pass_at_1_plus_ci_high": round(hi, 4),
            "n_samples_per_problem": 1, "sampling": "greedy(temp=0)",
            "hub_license": LICENSE.get(model_id, "unknown"),
            "harness": "evalplus", "serving": "vllm-0.23.0 (apptainer, sm_120 RTX Pro 6000)",
            "dtype": "bfloat16", "contamination": "regression-only (HE+/MBPP+ likely in pretrain)",
        })
        print(f"  {model_id:45s} {bench:14s} base={base:.3f} plus={plus:.3f} (n={len(status)})")

    if not lb_rows:
        print("No complete cells found; nothing to publish."); return
    lb = pd.DataFrame(lb_rows).sort_values(["benchmark", "pass_at_1_plus"], ascending=[True, False])
    lb.to_parquet(out / "leaderboard" / "leaderboard.parquet", index=False)
    print("\n=== LEADERBOARD ===")
    print(lb.to_string(index=False))

    # dataset cards
    (out / "results" / "README.md").write_text(_results_card())
    (out / "leaderboard" / "README.md").write_text(_leaderboard_card(lb))

    if args.no_upload:
        print(f"\n[--no-upload] wrote {n_cells} cells under {out}"); return

    from huggingface_hub import HfApi
    api = HfApi()
    for repo, sub in [(RESULTS_REPO, "results"), (LEADERBOARD_REPO, "leaderboard")]:
        api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
        print(f"uploading -> https://huggingface.co/datasets/{repo}")
        api.upload_folder(folder_path=str(out / sub), repo_id=repo, repo_type="dataset",
                          commit_message="benchForge v1: Qwen2.5/3-Coder on HumanEval+/MBPP+ (RTX Pro 6000, vLLM)")
    print("\nDONE. Leaderboard: https://huggingface.co/datasets/" + LEADERBOARD_REPO)

def _results_card():
    return ("---\nlicense: apache-2.0\ntags: [code-generation, evaluation, benchForge]\n"
            "configs:\n- config_name: default\n  data_files: 'benchmark=*/model=*/*.parquet'\n---\n\n"
            "# benchForge results (per-sample)\n\n"
            "Per-sample generations + pass/fail for code-LLM benchmarks, produced by "
            "[benchForge](https://github.com/D4vidHuang/benchForge) on idle TU Delft DAIC "
            "**RTX Pro 6000 (Blackwell, sm_120)** GPUs via vLLM (apptainer) + EvalPlus scoring. "
            "Hive-partitioned `benchmark=<b>/model=<org_model>/`. Greedy (temp=0) pass@1. "
            "Aggregates: [benchforge-leaderboard](https://huggingface.co/datasets/D4vidHuang/benchforge-leaderboard).\n")

def _leaderboard_card(lb):
    tbl = lb[["model_id","benchmark","pass_at_1_base","pass_at_1_plus",
              "pass_at_1_plus_ci_low","pass_at_1_plus_ci_high","n_problems"]].to_markdown(index=False)
    return ("---\nlicense: apache-2.0\ntags: [leaderboard, code-generation, benchForge]\n"
            "configs:\n- config_name: default\n  data_files: 'leaderboard.parquet'\n---\n\n"
            "# benchForge Leaderboard (v1)\n\n"
            "Reproducible code-LLM evaluation forged on idle TU Delft DAIC **RTX Pro 6000 "
            "(Blackwell, sm_120)** GPUs. Generation: vLLM 0.23 (apptainer SIF), bf16, greedy "
            "temp=0. Scoring: EvalPlus. **Headline = HumanEval+/MBPP+ (`plus`) pass@1** with a "
            "bootstrap-over-problems 95% CI. Base = original HumanEval/MBPP tests.\n\n"
            "> Honest caveat: HumanEval+/MBPP+ are almost certainly in pretraining corpora, so "
            "these are **comparison/regression** numbers, not contamination-free. Code + method: "
            "[github.com/D4vidHuang/benchForge](https://github.com/D4vidHuang/benchForge).\n\n"
            f"{tbl}\n")

if __name__ == "__main__":
    main()
