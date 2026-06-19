# `daic/` — the real benchForge pipeline that ran on DAIC

> **Important:** these scripts are the **actual pipeline** that produced
> [the published leaderboard](https://huggingface.co/datasets/D4vidHuang/benchforge-leaderboard)
> (see [`../RESULTS.md`](../RESULTS.md)). The `benchforge/` Python package at the repo root is the
> original *design scaffold* — its `cli` execution internals are still `NotImplementedError` stubs.
> Folding these runners into `benchforge.cli` is future work; until then, `daic/` is the source of truth.

## What's here
**`bin/`** — cluster-side scripts (deployed to `$BENCHFORGE_SCRATCH/bin/`, run via `sbatch`):
- `setup.sbatch` — pull the vLLM image to a SIF on scratch (`--mem=0`; OCI→squashfs is memory-hungry).
- `sif_test.sh` — sanity-check the SIF runs + prints vLLM/torch/CUDA versions.
- `eval_model.sbatch` — serve vLLM + generate (`bf_eval.py`) + score with EvalPlus, for HumanEval+/MBPP+.
- `bf_eval.py` — EvalPlus generation client (chat `/v1`, EvalPlus problem set + sanitizer).
- `rescore.sbatch` — re-run `evalplus.evaluate` on existing samples (EvalPlus caches a stale `*_eval_results.json`; this deletes it first).
- `eval_crux.sbatch` + `bf_crux.py` — CRUXEval-I/-O generate **and** execution-score in one pass (Direct 2-shot prompts, fork+timeout subprocess assert).
- `lcb_stage.sbatch` — `hf_hub_download` the LiveCodeBench release_v6 shards (bypasses the dead `trust_remote_code` loader; `HF_HUB_DISABLE_XET=1`).
- `eval_lcb_gen.sbatch` + `bf_lcb_gen.py` — LiveCodeBench generation (official LCB prompt, concurrent requests, last-fence extraction).
- `lcb_score.sbatch` + `bf_lcb_score.py` — LiveCodeBench scoring via the **vendored** `lcb_runner` `codegen_metrics` (test cases decoded from the staged shards), full + clean-window pass@1.

**`vendor/lcb_runner/`** — 4 files vendored verbatim from [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench)
(see `NOTICE`); used via `PYTHONPATH` for bit-faithful LCB scoring. Deps: numpy + tqdm only.

**`bf_upload.py` / `bf_upload2.py`** — Mac-side consolidated uploader: pulls the per-cell results,
rebuilds the aggregate leaderboard (bootstrap CIs, per-model `hub_license` + `osi_approved`), and
publishes `benchforge-results` + `benchforge-leaderboard`. `bf_upload2.py` is the current one
(EvalPlus + CRUXEval + LiveCodeBench). The HF **write** token is supplied via `HF_TOKEN` env at
upload time and never written to disk or the cluster.

## DAIC facts this pipeline assumes (verified mid-2026)
- GPU gres `gpu:nvidia_rtx_pro_6000:1`, partition `all`, account `testusers`; **compute nodes have internet**.
- `$HOME` has a tiny quota — use project scratch (`/tudelft.net/staff-umbrella/<project>/benchforge-scratch`).
- apptainer: keep `APPTAINER_CACHEDIR` on node-local `/tmp` (NFS can't chmod it); run the SIF from a
  valid copy (a quota-truncated SIF fails squashfuse); redirect `$HOME` via `apptainer --home <node-local>`
  (so flashinfer/triton/HF caches don't hit the read-only `~/.cache` symlink) and `--bind` the scratch path.
- Co-located jobs (2 GPUs/node) **must** use a per-job `/tmp` dir + per-job vLLM `--port` (else port-8000 clash).
- `sbatch --export` is comma-split — don't put commas in a value (CRUX/EvalPlus use `:`-delimited `BENCHES`).

## End-to-end (per model)
```bash
SCR=/tudelft.net/staff-umbrella/<project>/benchforge-scratch
# one-time: sbatch bin/setup.sbatch ; sbatch bin/lcb_stage.sbatch ; stage cruxeval test.jsonl into $SCR/data/
sbatch --export=ALL,MODEL=<hf-id>,BENCHES=humanevalplus:mbppplus,LIMIT=0,RUNTAG=v1 bin/eval_model.sbatch
sbatch --export=ALL,MODEL=<hf-id>,LIMIT=0,RUNTAG=v1 bin/eval_crux.sbatch
sbatch --export=ALL,MODEL=<hf-id>,LIMIT=0,RUNTAG=v1 bin/eval_lcb_gen.sbatch   # then:
sbatch --export=ALL,MODEL=<hf-id>,RUNTAG=v1 bin/lcb_score.sbatch
# then on the Mac (with an HF write token):
HF_TOKEN=hf_xxx python bf_upload2.py --runs <pulled runs/v1 tree>
```
DeepSeek-Coder-V2-Lite needs `--trust-remote-code` (already in the serve commands). Base/non-chat-template
models (e.g. base StarCoder2) need a `/v1/completions` path not yet implemented here.
