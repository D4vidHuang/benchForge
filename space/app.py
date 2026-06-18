"""benchForge leaderboard Space — pure render of the published aggregate dataset.

At startup we load D4vidHuang/benchforge-leaderboard into a pandas DataFrame and
hand it to the maintained ``gradio_leaderboard.Leaderboard`` component (search /
filter / column-select for free). No evaluation runs here — generation + sandboxed
scoring happen on DAIC; this Space only visualizes what was published, so new
results appear with zero rebuild (just a Space restart / dataset refresh).

The app degrades gracefully: if the dataset is absent or the custom component is
not installed, it still renders (a placeholder frame / a plain Dataframe) with a
clear message rather than crashing the Space.
"""

from __future__ import annotations

import gradio as gr
import pandas as pd

LEADERBOARD_DATASET = "D4vidHuang/benchforge-leaderboard"
RESULTS_DATASET = "D4vidHuang/benchforge-results"
REPO_URL = "https://github.com/D4vidHuang/benchForge"

# Columns we prefer to surface first when present (the aggregate schema; the
# published parquet may carry these with or without an "agg." prefix).
_PREFERRED_ORDER = [
    "model_id", "benchmark", "scenario",
    "pass_at_1", "pass_at_1_ci_low", "pass_at_1_ci_high",
    "pass_at_5", "pass_at_10",
    "n_problems", "n_samples_per_problem",
    "metric_raw", "metric_normalized",
    "contamination_flag", "contamination_window",
    "hub_license", "model_revision_sha", "benchmark_version",
]


def _strip_prefix(df: pd.DataFrame) -> pd.DataFrame:
    """Drop a leading 'agg.' on column names so the view is clean either way."""
    return df.rename(columns={c: c[4:] for c in df.columns if c.startswith("agg.")})


def _placeholder() -> pd.DataFrame:
    """Shown before any results are published, so the Space always renders."""
    return pd.DataFrame(
        {
            "model_id": ["— no results published yet —"],
            "benchmark": [""],
            "pass_at_1": [float("nan")],
            "note": [f"Run benchForge on DAIC, then `cli publish` to populate {LEADERBOARD_DATASET}."],
        }
    )


def load_leaderboard() -> pd.DataFrame:
    """Load the aggregate leaderboard dataset; fall back to a placeholder frame."""
    try:
        from datasets import load_dataset

        ds = load_dataset(LEADERBOARD_DATASET, split="train")
        df = ds.to_pandas()
        if df is None or df.empty:
            return _placeholder()
        df = _strip_prefix(df)
        # Reorder: preferred columns first (those present), then the rest.
        cols = [c for c in _PREFERRED_ORDER if c in df.columns]
        cols += [c for c in df.columns if c not in cols]
        df = df[cols]
        if "pass_at_1" in df.columns:
            df = df.sort_values("pass_at_1", ascending=False, na_position="last").reset_index(drop=True)
        return df
    except Exception as exc:  # dataset missing / private / offline — render anyway
        ph = _placeholder()
        ph.loc[0, "note"] = f"Could not load {LEADERBOARD_DATASET}: {exc}"
        return ph


_INTRO = f"""
# 🔩 benchForge Leaderboard

Reproducible code/LLM evaluation forged on **idle** TU Delft DAIC RTX Pro 6000
(Blackwell, sm_120) GPUs. Sibling of [preCal]. Code: [{REPO_URL}]({REPO_URL}).

**Headline = greedy temperature-0 pass@1.** `pass@k` only when `n ≥ k` (unbiased
Chen et al. estimator); every cell carries a bootstrap-over-problems 95% CI.
vLLM batched decoding isn't bitwise-deterministic, so the reproducible quantity is
the *score* (with quantified variance), not the exact tokens. Only **LiveCodeBench**
(date-windowed) is reported contamination-clean; the rest are comparison-only.
Per-sample evidence: [`{RESULTS_DATASET}`](https://huggingface.co/datasets/{RESULTS_DATASET}).
"""


def build_demo() -> gr.Blocks:
    df = load_leaderboard()
    with gr.Blocks(title="benchForge Leaderboard") as demo:
        gr.Markdown(_INTRO)
        try:
            from gradio_leaderboard import Leaderboard

            Leaderboard(
                value=df,
                search_columns=[c for c in ("model_id", "benchmark", "scenario") if c in df.columns],
                datatype=None,
            )
        except Exception:
            # Custom component unavailable: plain (still searchable/sortable) table.
            gr.Markdown("_`gradio_leaderboard` not installed — showing a plain table._")
            gr.Dataframe(value=df, interactive=False, wrap=True)
    return demo


if __name__ == "__main__":
    build_demo().launch()
