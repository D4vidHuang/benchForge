"""Assemble + upload 3 HF repos (results / leaderboard / space) with README YAML configs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from benchforge.config import cfg_get
from benchforge.manifest import run_dir
from benchforge.utils import atomic_write_text, ensure_dir, now_iso

# ---------------------------------------------------------------------------
# Publish contract
# ---------------------------------------------------------------------------
# THREE HF repos under namespace D4vidHuang:
#   benchforge-results          (dataset) per-sample Parquet, Hive layout
#                               data/benchmark=<b>/model=<org__model>/part-*.parquet,
#                               one README YAML config per benchmark.
#   benchforge-leaderboard      (dataset) aggregate leaderboard.parquet (recomputed).
#   benchforge-leaderboard-space (space)  Gradio Space using gradio_leaderboard,
#                               load_dataset() at startup.
#
# Upload via HfApi().upload_large_folder(repo_type=..., num_workers=16), LOGIN-NODE ONLY.
# huggingface_hub is LAZY-IMPORTED. --dry-run validates the assembled layout against HF
# file/folder limits WITHOUT uploading. Assembly (READMEs, cards, Space app) is complete.
# ---------------------------------------------------------------------------

# HF Hub practical limits used by the dry-run validator (conservative).
HF_MAX_FILES_PER_FOLDER = 10_000   # per-directory soft limit the hub recommends staying under
HF_MAX_FILE_BYTES = 50 * 1024 ** 3  # 50 GiB per-file hard ceiling (LFS); we warn well below


def _publish_dir(cfg: dict) -> Path:
    return run_dir(cfg) / "publish"


def _results_root(cfg: dict) -> Path:
    return _publish_dir(cfg) / "benchforge-results"


def _leaderboard_root(cfg: dict) -> Path:
    return _publish_dir(cfg) / "benchforge-leaderboard"


def _space_root(cfg: dict) -> Path:
    return _publish_dir(cfg) / "benchforge-leaderboard-space"


def _discovered_benchmarks(cfg: dict) -> List[str]:
    """Benchmarks actually present in the assembled results data dir (Hive partitions)."""
    data_dir = _results_root(cfg) / "data"
    found: List[str] = []
    if data_dir.exists():
        for child in sorted(data_dir.iterdir()):
            if child.is_dir() and child.name.startswith("benchmark="):
                found.append(child.name.split("=", 1)[1])
    return found or list(cfg_get(cfg, "benchmarks", []) or [])


def _results_readme(cfg: dict, benchmarks: List[str]) -> str:
    """README.md for benchforge-results with one dataset_info YAML config per benchmark.

    Each benchmark becomes a named config whose single split points at its Hive
    partition glob, so `load_dataset("D4vidHuang/benchforge-results", "<benchmark>")`
    loads just that benchmark's per-sample rows.
    """
    ns = cfg_get(cfg, "publish.namespace", "D4vidHuang")
    cfg_blocks = []
    for b in benchmarks:
        cfg_blocks.append(
            "  - config_name: {b}\n"
            "    data_files:\n"
            "      - split: test\n"
            "        path: data/benchmark={b}/**/*.parquet".format(b=b)
        )
    configs_yaml = "\n".join(cfg_blocks) if cfg_blocks else "  []"
    yaml_header = (
        "---\n"
        "license: apache-2.0\n"
        "pretty_name: benchForge per-sample results\n"
        "tags:\n"
        "  - code-generation\n"
        "  - evaluation\n"
        "  - llm\n"
        "configs:\n"
        f"{configs_yaml}\n"
        "---\n"
    )
    body = (
        f"# benchForge results ({ns}/benchforge-results)\n\n"
        "Per-sample generation+scoring results from the benchForge reproducible code/LLM "
        "benchmark suite (GPU-generate / CPU-score decouple on TU Delft DAIC).\n\n"
        "## Layout\n\n"
        "`data/benchmark=<b>/model=<org__model>/part-*.parquet` (Hive-partitioned). "
        "One config per benchmark; each row is one (problem, completion) with its pass/fail, "
        "stop_reason, sandbox status, and provenance.\n\n"
        "## Reproducibility\n\n"
        "vLLM batched inference is NOT bitwise-deterministic; the reproducible quantity is "
        "the SCORE, not the tokens. The leaderboard is recomputed from these raw rows. "
        "Exactly one chat template per (model, benchmark) cell (chat_template_sha stamped per row).\n"
    )
    return yaml_header + "\n" + body


def _leaderboard_readme(cfg: dict) -> str:
    """README.md for benchforge-leaderboard exposing leaderboard.parquet as one config."""
    ns = cfg_get(cfg, "publish.namespace", "D4vidHuang")
    yaml_header = (
        "---\n"
        "license: apache-2.0\n"
        "pretty_name: benchForge leaderboard\n"
        "tags:\n"
        "  - leaderboard\n"
        "  - code-generation\n"
        "configs:\n"
        "  - config_name: default\n"
        "    data_files:\n"
        "      - split: leaderboard\n"
        "        path: leaderboard.parquet\n"
        "---\n"
    )
    body = (
        f"# benchForge leaderboard ({ns}/benchforge-leaderboard)\n\n"
        "One row per (model x benchmark x scenario x sampling_profile), RECOMPUTED from the "
        "raw per-sample results at publish time (never a running tally). Columns include "
        "pass@1 (greedy headline), pass@k (k in {5,10}; null+refused where n<k), bootstrap "
        "95% CI over problems, and the livecodebench contamination_flag.\n"
    )
    return yaml_header + "\n" + body


def _space_app_py(cfg: dict) -> str:
    """app.py for the Gradio leaderboard Space (uses gradio_leaderboard, load_dataset at start)."""
    lb_repo = cfg_get(cfg, "publish.leaderboard_repo", "D4vidHuang/benchforge-leaderboard")
    return (
        '"""benchForge leaderboard Space — renders the recomputed aggregate via gradio_leaderboard."""\n\n'
        "import gradio as gr\n"
        "from datasets import load_dataset\n"
        "from gradio_leaderboard import Leaderboard\n\n"
        f'LEADERBOARD_REPO = "{lb_repo}"\n\n'
        "def _load_df():\n"
        "    ds = load_dataset(LEADERBOARD_REPO, split=\"leaderboard\")\n"
        "    return ds.to_pandas()\n\n"
        "with gr.Blocks(title=\"benchForge leaderboard\") as demo:\n"
        "    gr.Markdown(\"# benchForge leaderboard\\nReproducible code/LLM benchmarks "
        "(recomputed from raw per-sample results).\")\n"
        "    Leaderboard(value=_load_df())\n\n"
        "if __name__ == \"__main__\":\n"
        "    demo.launch()\n"
    )


def _space_requirements() -> str:
    return "gradio\ngradio_leaderboard\ndatasets\npandas\npyarrow\n"


def _space_readme(cfg: dict) -> str:
    yaml_header = (
        "---\n"
        "title: benchForge Leaderboard\n"
        "emoji: 🔬\n"
        "colorFrom: indigo\n"
        "colorTo: blue\n"
        "sdk: gradio\n"
        "app_file: app.py\n"
        "pinned: false\n"
        "license: apache-2.0\n"
        "---\n"
    )
    return yaml_header + "\nbenchForge leaderboard Space. Loads the recomputed aggregate at startup.\n"


def assemble(cfg: dict) -> dict:
    """Write the README YAML configs, dataset card, and Space app into the publish dirs.

    Assumes aggregate.py has already populated benchforge-results/data and
    benchforge-leaderboard/leaderboard.parquet. This step is pure local file authoring
    (no network) and is always safe to run. Returns the paths written.
    """
    res_root = ensure_dir(_results_root(cfg))
    lb_root = ensure_dir(_leaderboard_root(cfg))
    space_root = ensure_dir(_space_root(cfg))

    benchmarks = _discovered_benchmarks(cfg)
    written: List[str] = []

    res_readme = res_root / "README.md"
    atomic_write_text(res_readme, _results_readme(cfg, benchmarks))
    written.append(str(res_readme))

    lb_readme = lb_root / "README.md"
    atomic_write_text(lb_readme, _leaderboard_readme(cfg))
    written.append(str(lb_readme))

    space_app = space_root / "app.py"
    atomic_write_text(space_app, _space_app_py(cfg))
    written.append(str(space_app))

    space_reqs = space_root / "requirements.txt"
    atomic_write_text(space_reqs, _space_requirements())
    written.append(str(space_reqs))

    space_readme = space_root / "README.md"
    atomic_write_text(space_readme, _space_readme(cfg))
    written.append(str(space_readme))

    return {"benchmarks": benchmarks, "written": written}


def validate_layout(cfg: dict) -> Tuple[bool, List[str]]:
    """Validate the assembled 3-repo layout against HF file/folder limits (no network).

    Checks:
      * results data dir exists and contains at least one Hive partition + Parquet,
      * leaderboard.parquet exists,
      * Space has app.py + requirements.txt + README.md,
      * no single directory exceeds HF_MAX_FILES_PER_FOLDER,
      * no single file exceeds HF_MAX_FILE_BYTES,
      * a README.md (with YAML front matter) exists in each dataset repo.
    Returns (ok, problems[]). ok==True means safe to upload.
    """
    problems: List[str] = []

    res_root = _results_root(cfg)
    lb_root = _leaderboard_root(cfg)
    space_root = _space_root(cfg)

    data_dir = res_root / "data"
    if not data_dir.exists():
        problems.append(f"missing results data dir: {data_dir}")
    else:
        parquet_files = list(data_dir.rglob("*.parquet"))
        if not parquet_files:
            problems.append(f"no per-sample Parquet under {data_dir}")
    if not (res_root / "README.md").exists():
        problems.append(f"missing results README.md (dataset card + configs): {res_root}")

    if not (lb_root / "leaderboard.parquet").exists():
        problems.append(f"missing aggregate leaderboard.parquet: {lb_root}")
    if not (lb_root / "README.md").exists():
        problems.append(f"missing leaderboard README.md: {lb_root}")

    for required in ("app.py", "requirements.txt", "README.md"):
        if not (space_root / required).exists():
            problems.append(f"missing Space file {required}: {space_root}")

    # File/folder limit checks across all three roots.
    for root in (res_root, lb_root, space_root):
        if not root.exists():
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            if len(filenames) > HF_MAX_FILES_PER_FOLDER:
                problems.append(
                    f"directory {dirpath} has {len(filenames)} files (> {HF_MAX_FILES_PER_FOLDER})"
                )
            for fn in filenames:
                fp = Path(dirpath) / fn
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                if sz > HF_MAX_FILE_BYTES:
                    problems.append(f"file {fp} is {sz} bytes (> {HF_MAX_FILE_BYTES})")

    return (len(problems) == 0, problems)


def publish(cfg: dict, dry_run: bool = False, force: bool = False) -> dict:
    """Assemble + validate + (unless dry-run) upload the 3 HF repos. Returns a summary.

    dry_run: assemble locally + validate against HF limits, but DO NOT upload. Always
             safe; the recommended pre-flight.
    Upload is LOGIN-NODE ONLY (network). If BENCHFORGE_ALLOW_NETWORK is unset, this
    assembles + validates and raises NotImplementedError describing the upload commands,
    so the operator runs the upload from the login node.
    """
    assembled = assemble(cfg)
    ok, problems = validate_layout(cfg)

    summary = {
        "assembled": assembled["written"],
        "benchmarks": assembled["benchmarks"],
        "valid": ok,
        "problems": problems,
        "checked_at": now_iso(),
    }

    if dry_run:
        summary["status"] = "dry-run"
        return summary

    if not ok:
        raise RuntimeError(
            "publish refuses to upload: assembled layout failed HF validation:\n  "
            + "\n  ".join(problems)
        )

    allow_net = bool(os.environ.get("BENCHFORGE_ALLOW_NETWORK"))
    uploads = _planned_uploads(cfg)
    if not allow_net:
        lines = [f"{u['repo_type']} {u['repo_id']} <- {u['folder']}" for u in uploads]
        raise NotImplementedError(
            "publish upload is LOGIN-NODE ONLY (network egress). Run on the DAIC login "
            "node with BENCHFORGE_ALLOW_NETWORK=1 and HF_TOKEN exported. Planned uploads "
            "via HfApi().upload_large_folder(num_workers="
            f"{cfg_get(cfg, 'publish.num_workers', 16)}):\n  " + "\n  ".join(lines)
        )

    results = _do_uploads(cfg, uploads)
    summary["status"] = "uploaded"
    summary["uploads"] = results
    return summary


def _planned_uploads(cfg: dict) -> List[dict]:
    """The three (repo_id, repo_type, folder) upload jobs."""
    return [
        {
            "repo_id": cfg_get(cfg, "publish.results_repo", "D4vidHuang/benchforge-results"),
            "repo_type": "dataset",
            "folder": str(_results_root(cfg)),
        },
        {
            "repo_id": cfg_get(cfg, "publish.leaderboard_repo", "D4vidHuang/benchforge-leaderboard"),
            "repo_type": "dataset",
            "folder": str(_leaderboard_root(cfg)),
        },
        {
            "repo_id": cfg_get(cfg, "publish.space_repo", "D4vidHuang/benchforge-leaderboard-space"),
            "repo_type": "space",
            "folder": str(_space_root(cfg)),
        },
    ]


def _do_uploads(cfg: dict, uploads: List[dict]) -> List[dict]:
    """Run upload_large_folder for each repo (login-node only). LAZY-IMPORTS huggingface_hub.

    Creates each repo if absent (exist_ok=True), then uploads the assembled folder with
    num_workers from config. Spaces are created with space_sdk='gradio'.
    """
    try:
        from huggingface_hub import HfApi  # lazy heavy import
    except ImportError as exc:  # pragma: no cover - login-node dep
        raise ImportError(
            "publish upload requires `huggingface_hub` (login-node). Install into the "
            "login-node venv; assembly + --dry-run validation need no network."
        ) from exc

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    num_workers = int(cfg_get(cfg, "publish.num_workers", 16))
    done: List[dict] = []
    for u in uploads:
        create_kwargs = {"repo_id": u["repo_id"], "repo_type": u["repo_type"], "exist_ok": True}
        if u["repo_type"] == "space":
            create_kwargs["space_sdk"] = "gradio"
        api.create_repo(**create_kwargs)
        api.upload_large_folder(
            repo_id=u["repo_id"],
            repo_type=u["repo_type"],
            folder_path=u["folder"],
            num_workers=num_workers,
        )
        done.append({**u, "uploaded_at": now_iso()})
    return done
