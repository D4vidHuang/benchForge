"""benchForge leaderboard Space — renders D4vidHuang/benchforge-leaderboard.

Pure-render Gradio app (no custom component, so it builds reliably on the free CPU
tier). Loads the aggregate Parquet at startup, shows a models x benchmarks pass@1
pivot plus a detailed table with bootstrap 95% CIs and the LiveCodeBench clean-window
column. Eval itself runs on TU Delft DAIC; this Space only visualizes the published data.
"""
from __future__ import annotations
import gradio as gr
import pandas as pd

LB_REPO = "D4vidHuang/benchforge-leaderboard"
RESULTS_REPO = "D4vidHuang/benchforge-results"
GH = "https://github.com/D4vidHuang/benchForge"

BLABEL = {"humanevalplus": "HumanEval+", "mbppplus": "MBPP+", "livecodebench": "LiveCodeBench",
          "cruxeval_i": "CRUXEval-I", "cruxeval_o": "CRUXEval-O", "livecodebench_clean": "LiveCodeBench (clean)"}
ORDER = ["humanevalplus", "mbppplus", "cruxeval_i", "cruxeval_o", "livecodebench", "livecodebench_clean"]


def _short(m): return m.split("/")[-1]


def _col(r):
    if r["benchmark"] == "cruxeval":
        return f"cruxeval_{str(r['scenario']).split('_')[-1]}"
    return r["benchmark"]


def load_frames():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(LB_REPO, "leaderboard.parquet", repo_type="dataset")
    df = pd.read_parquet(p)
    df["col"] = df.apply(_col, axis=1)
    df["Model"] = df["model_id"].map(_short)

    piv = df.pivot_table(index="Model", columns="col", values="pass_at_1", aggfunc="first")
    if "livecodebench" in df["benchmark"].values and "pass_at_1_clean" in df.columns:
        clean = df[df["benchmark"] == "livecodebench"][["Model", "pass_at_1_clean"]].set_index("Model")["pass_at_1_clean"]
        piv["livecodebench_clean"] = clean
    piv = piv[[c for c in ORDER if c in piv.columns]].rename(columns=BLABEL)
    piv = (piv * 100).round(1)
    sort_col = "HumanEval+" if "HumanEval+" in piv.columns else piv.columns[0]
    piv = piv.sort_values(sort_col, ascending=False).reset_index()

    det = df[["Model", "benchmark", "scenario", "n_problems", "pass_at_1",
              "pass_at_1_ci_low", "pass_at_1_ci_high", "pass_at_1_clean", "contamination"]].copy()
    for c in ("pass_at_1", "pass_at_1_ci_low", "pass_at_1_ci_high", "pass_at_1_clean"):
        det[c] = (det[c] * 100).round(1)
    det = det.rename(columns={"pass_at_1": "pass@1 %", "pass_at_1_ci_low": "CI_low",
                              "pass_at_1_ci_high": "CI_high", "pass_at_1_clean": "clean %", "n_problems": "n"})
    det = det.sort_values(["benchmark", "scenario", "pass@1 %"], ascending=[True, True, False]).reset_index(drop=True)
    return piv, det


INTRO = f"""
# 🔩 benchForge Leaderboard

Reproducible code-LLM evaluation **forged on idle TU Delft DAIC RTX Pro 6000 (Blackwell, sm_120) GPUs**.
Generation: vLLM 0.23 (apptainer), bfloat16, greedy (temperature 0). Scoring: EvalPlus (HumanEval+/MBPP+),
a self-contained execute-and-assert scorer (CRUXEval-I/-O, Direct 2-shot), and the vendored official
`lcb_runner` harness (LiveCodeBench, release_v6). Every cell carries a bootstrap-over-problems 95% CI.

Code & method: [{GH}]({GH}) · per-sample data: [{RESULTS_REPO}](https://huggingface.co/datasets/{RESULTS_REPO})
"""

NOTES = """
### How to read this
- **pass@1 (%)** is greedy, single-sample. **HumanEval+/MBPP+** use the harder "plus" test sets.
  **CRUXEval-I/-O** are input/output prediction (Direct, no-CoT) — comparable to the paper's *Direct* column.
- **LiveCodeBench (clean)** = the contamination-controlled subset (problems released *after* each model's
  training cutoff). The gap vs the full set is the contamination signal LCB is designed to expose.
  *Qwen3-Coder-30B-A3B was released after release_v6 ends, so it has no clean subset (—).*
- **Honest caveat:** HumanEval+/MBPP+/CRUXEval are almost certainly in pretraining corpora — treat them as
  **regression/comparison** numbers, not contamination-free. LiveCodeBench (clean) is the defensible signal.
- Qwen2.5-Coder-32B/30B-A3B had ~8–11% empty code extractions on LCB (truncation at 4096 tokens) → counted as
  fails, so their LCB numbers are mildly conservative.
"""


def build():
    with gr.Blocks(title="benchForge Leaderboard", theme=gr.themes.Soft()) as demo:
        gr.Markdown(INTRO)
        try:
            piv, det = load_frames()
            gr.Markdown("## pass@1 (%) — models × benchmarks")
            gr.Dataframe(piv, interactive=False, wrap=True)
            with gr.Accordion("Detailed table — 95% CIs, clean-window, contamination labels", open=False):
                gr.Dataframe(det, interactive=False, wrap=True)
        except Exception as e:
            gr.Markdown(f"⚠️ Could not load `{LB_REPO}`: `{e}`")
        gr.Markdown(NOTES)
    return demo


if __name__ == "__main__":
    build().launch()
