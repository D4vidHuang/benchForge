#!/usr/bin/env python3
"""Consolidated benchForge uploader: ingest the full runs/<tag> tree (EvalPlus
HumanEval+/MBPP+ AND CRUXEval-I/-O) and rebuild + republish the per-sample dataset
+ aggregate leaderboard to HF (D4vidHuang). Idempotent overwrite of both repos.

Local input layout (pulled from the cluster):
  runs/<slug>/humanevalplus/{evaluate.out, samples_eval_results.json, benchforge_samples.jsonl}
  runs/<slug>/mbppplus/{...}
  runs/<slug>/cruxeval/cruxeval_i/benchforge_samples.jsonl    (rows carry a 'passed' bool)
  runs/<slug>/cruxeval/cruxeval_o/benchforge_samples.jsonl
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from benchforge.metrics import bootstrap_ci  # noqa: E402
import pandas as pd  # noqa: E402

NS = "D4vidHuang"
RESULTS_REPO, LEADERBOARD_REPO = f"{NS}/benchforge-results", f"{NS}/benchforge-leaderboard"
LICENSE_MAP = {  # per-model hub license; OSI-approved flag drives output segregation
    "Qwen/Qwen2.5-Coder-7B-Instruct": ("apache-2.0", True),
    "Qwen/Qwen2.5-Coder-14B-Instruct": ("apache-2.0", True),
    "Qwen/Qwen2.5-Coder-32B-Instruct": ("apache-2.0", True),
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": ("apache-2.0", True),
    "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct": ("deepseek-license (non-OSI)", False),
    "bigcode/starcoder2-15b-instruct-v0.1": ("bigcode-openrail-m (non-OSI)", False),
}
def lic(model_id): return LICENSE_MAP.get(model_id, ("other (non-OSI)", False))
SERVING = "vllm-0.23.0 (apptainer, sm_120 RTX Pro 6000)"
HARNESS = {"humanevalplus": "evalplus", "mbppplus": "evalplus", "cruxeval": "cruxeval(direct,2-shot)",
           "livecodebench": "livecodebench(vendored official codegen_metrics)"}

def parse_pass1(txt):
    v = [float(x) for x in re.findall(r"pass@1:\s*([0-9.]+)", txt)]
    return (v[0] if v else None, v[1] if len(v) > 1 else (v[0] if v else None))

def evalplus_status(p):
    d = json.loads(Path(p).read_text()); e = d.get("eval", d)
    return {t: (a[0].get("base_status") == "pass", a[0].get("plus_status") == "pass") for t, a in e.items()}

def rows_to_df(rows, model_id, benchmark, scenario):
    df = pd.DataFrame(rows); df["model_id"] = model_id; df["benchmark"] = benchmark; df["scenario"] = scenario
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=str(REPO / ".daic" / "publish"))
    ap.add_argument("--no-upload", action="store_true")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    (out / "results").mkdir(parents=True, exist_ok=True); (out / "leaderboard").mkdir(parents=True, exist_ok=True)
    lb = []

    for sdir in sorted(p for p in runs.iterdir() if p.is_dir()):
        slug = sdir.name; model_id = slug.replace("_", "/", 1)
        # ---- EvalPlus cells ----
        for bench in ("humanevalplus", "mbppplus"):
            cell = sdir / bench
            ev, res, samp = cell / "evaluate.out", cell / "samples_eval_results.json", cell / "benchforge_samples.jsonl"
            if not (ev.exists() and res.exists() and samp.exists()): continue
            base, plus = parse_pass1(ev.read_text(errors="ignore"))
            st = evalplus_status(res)
            rows = [json.loads(l) for l in samp.read_text().splitlines() if l.strip()]
            if not rows or plus is None: continue
            df = rows_to_df(rows, model_id, bench, "default")
            df["base_passed"] = df["task_id"].map(lambda t: st.get(t, (False, False))[0])
            df["passed"] = df["task_id"].map(lambda t: st.get(t, (False, False))[1])  # headline = plus
            _emit_parquet(out, df, bench, slug)
            vec = [1.0 if st.get(t, (False, False))[1] else 0.0 for t in sorted(st)]
            lo, hi = bootstrap_ci(vec, iters=10000, seed=1234)
            lb.append(_lbrow(model_id, bench, "default", len(st), plus, base, plus, lo, hi))
            print(f"  {model_id:42s} {bench:14s} base={base:.3f} plus={plus:.3f} n={len(st)}")
        # ---- CRUXEval cells ----
        for scen in ("cruxeval_i", "cruxeval_o"):
            samp = sdir / "cruxeval" / scen / "benchforge_samples.jsonl"
            if not samp.exists(): continue
            rows = [json.loads(l) for l in samp.read_text().splitlines() if l.strip()]
            if not rows: continue
            df = rows_to_df(rows, model_id, "cruxeval", scen)
            df["passed"] = df["passed"].astype(bool)
            _emit_parquet(out, df, "cruxeval", slug, scen)
            vec = [1.0 if bool(r.get("passed")) else 0.0 for r in rows]
            p1 = sum(vec) / len(vec); lo, hi = bootstrap_ci(vec, iters=10000, seed=1234)
            lb.append(_lbrow(model_id, "cruxeval", scen, len(rows), p1, None, None, lo, hi))
            print(f"  {model_id:42s} {('cruxeval/'+scen):20s} pass@1={p1:.3f} n={len(rows)}")
        # ---- LiveCodeBench ----
        lcb = sdir / "livecodebench"
        samp, res, summ = lcb / "benchforge_samples.jsonl", lcb / "lcb_results.jsonl", lcb / "lcb_summary.json"
        if samp.exists() and res.exists() and summ.exists():
            s = json.loads(summ.read_text())
            rows = [json.loads(l) for l in samp.read_text().splitlines() if l.strip()]
            pmap = {}
            for l in res.read_text().splitlines():
                if l.strip():
                    d = json.loads(l); pmap[d["task_id"]] = bool(d["passed"])
            df = rows_to_df(rows, model_id, "livecodebench", "codegeneration")
            df["passed"] = df["task_id"].map(lambda t: pmap.get(t, False))
            _emit_parquet(out, df, "livecodebench", slug)
            vec = [1.0 if pmap.get(r["task_id"], False) else 0.0 for r in rows]
            lo, hi = bootstrap_ci(vec, iters=10000, seed=1234)
            row = _lbrow(model_id, "livecodebench", "codegeneration", len(rows), s["pass_at_1"], None, None, lo, hi)
            row["pass_at_1_clean"] = s.get("pass_at_1_clean")
            row["n_clean"] = s.get("n_clean")
            row["contamination"] = ("date-windowed clean subset reported (contest_date > model cutoff)"
                                    if s.get("n_clean") else "NO clean window (model released after v6 ends)")
            lb.append(row)
            print(f"  {model_id:42s} {'livecodebench':20s} pass@1={s['pass_at_1']:.3f} clean={s.get('pass_at_1_clean')} (n_clean={s.get('n_clean')})")

    if not lb: print("no cells found"); return
    df = pd.DataFrame(lb).sort_values(["benchmark", "scenario", "pass_at_1"], ascending=[True, True, False])
    df.to_parquet(out / "leaderboard" / "leaderboard.parquet", index=False)
    print("\n=== LEADERBOARD ===\n" + df[["model_id","benchmark","scenario","pass_at_1","pass_at_1_ci_low","pass_at_1_ci_high","n_problems"]].to_string(index=False))
    (out / "results" / "README.md").write_text(_results_card())
    (out / "leaderboard" / "README.md").write_text(_lb_card(df))
    if a.no_upload: print(f"\n[--no-upload] under {out}"); return
    from huggingface_hub import HfApi
    api = HfApi()
    for repo, sub in [(RESULTS_REPO, "results"), (LEADERBOARD_REPO, "leaderboard")]:
        api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
        print("uploading ->", repo)
        api.upload_folder(folder_path=str(out / sub), repo_id=repo, repo_type="dataset",
                          commit_message="benchForge v1: +CRUXEval-I/O (4 Qwen-Coder models; EvalPlus + CRUXEval)")
    print("\nDONE: https://huggingface.co/datasets/" + LEADERBOARD_REPO)

def _emit_parquet(out, df, bench, slug, scen=None):
    part = out / "results" / f"benchmark={bench}" / f"model={slug}"
    part.mkdir(parents=True, exist_ok=True)
    df.to_parquet(part / (f"part-{scen}.parquet" if scen else "part-0.parquet"), index=False)

def _lbrow(model_id, bench, scen, n, p1, base, plus, lo, hi):
    hub_license, osi = lic(model_id)
    return {"model_id": model_id, "benchmark": bench, "scenario": scen, "n_problems": n,
            "pass_at_1": round(p1, 4), "pass_at_1_ci_low": round(lo, 4), "pass_at_1_ci_high": round(hi, 4),
            "pass_at_1_base": (round(base, 4) if base is not None else None),
            "pass_at_1_plus": (round(plus, 4) if plus is not None else None),
            "n_samples_per_problem": 1, "sampling": "greedy(temp=0)", "hub_license": hub_license, "osi_approved": osi,
            "harness": HARNESS.get(bench, bench), "serving": SERVING, "dtype": "bfloat16",
            "contamination": ("regression-only (likely in pretrain)" if bench in ("humanevalplus","mbppplus","cruxeval") else "n/a")}

def _results_card():
    return ("---\nlicense: apache-2.0\ntags: [code-generation, code-reasoning, evaluation, benchForge]\n"
            "configs:\n- config_name: default\n  data_files: 'benchmark=*/model=*/*.parquet'\n---\n\n"
            "# benchForge results (per-sample)\n\nPer-sample generations + pass/fail for code-LLM benchmarks "
            "(HumanEval+, MBPP+ via EvalPlus; CRUXEval-I/-O execution-scored), produced by "
            "[benchForge](https://github.com/D4vidHuang/benchForge) on idle TU Delft DAIC RTX Pro 6000 "
            "(Blackwell, sm_120) GPUs via vLLM. Hive-partitioned `benchmark=<b>/model=<org_model>/`, "
            "`scenario` column distinguishes CRUXEval-I/-O. Greedy temp=0 pass@1. "
            "Aggregates: https://huggingface.co/datasets/D4vidHuang/benchforge-leaderboard\n")

def _lb_card(df):
    tbl = df[["model_id","benchmark","scenario","pass_at_1","pass_at_1_ci_low","pass_at_1_ci_high","n_problems"]].to_markdown(index=False)
    return ("---\nlicense: apache-2.0\ntags: [leaderboard, code-generation, code-reasoning, benchForge]\n"
            "configs:\n- config_name: default\n  data_files: 'leaderboard.parquet'\n---\n\n"
            "# benchForge Leaderboard (v1)\n\nReproducible code-LLM evaluation forged on idle TU Delft DAIC "
            "**RTX Pro 6000 (Blackwell, sm_120)** GPUs. vLLM 0.23 (apptainer), bf16, greedy temp=0, pass@1 "
            "with bootstrap-over-problems 95% CI. **HumanEval+/MBPP+** via EvalPlus (`pass_at_1`=plus set); "
            "**CRUXEval-I/-O** = input/output prediction, Direct (no-CoT), 2-shot, execution-scored "
            "(comparable to the paper's Direct column).\n\n> Honest caveat: HumanEval+/MBPP+/CRUXEval are likely "
            "in pretraining corpora -> **comparison/regression** numbers, not contamination-free. Method+code: "
            "[github.com/D4vidHuang/benchForge](https://github.com/D4vidHuang/benchForge).\n\n" + tbl + "\n")

if __name__ == "__main__":
    main()
