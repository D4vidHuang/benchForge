# ===========================================================================
# benchForge :: Makefile  (convenience wrappers over scripts/ + benchforge.cli)
# ===========================================================================
# All real work goes through `python -m benchforge.cli <subcommand>` or the
# scripts/ helpers; these targets just wire the common invocations. Mirrors
# preCal's Makefile so the two sibling projects feel identical to operate.
#
# Config selection:  make <target> CONFIG=configs/full_v1.yaml
# Array concurrency:  make generate CONC=%8     (sized live by resubmit_pending.sh)
# ---------------------------------------------------------------------------

SHELL        := /bin/bash
CONFIG       ?= configs/full_v1.yaml
SMOKE_CONFIG ?= configs/smoke.yaml
CONC         ?= %8
PY           := python -m benchforge.cli

# Resolve run name lazily (needs the env sourced for BENCHFORGE_SCRATCH only on
# the cluster; cfg.py reads it without touching scratch).
RUN_NAME      = $(shell python scripts/cfg.py $(CONFIG) run.name benchforge_v1)

.DEFAULT_GOAL := help

.PHONY: help setup probe autodetect sandbox-probe bootstrap check image \
        stage plan smoke generate score aggregate publish status verify \
        resubmit monitor test lint clean

help:  ## Show this help
	@echo "benchForge targets (CONFIG=$(CONFIG)):"
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
	  awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

# --------------------------- setup (login node) ----------------------------
setup: ## Create/update the uv .venv and install requirements
	bash scripts/setup_env.sh

probe: ## Discover DAIC partitions/gres/qos/scratch/scheduler params (read-only)
	bash scripts/daic_probe.sh

autodetect: ## Auto-detect GPU/CPU partition/gres/account/qos -> ~/.benchforge.env
	bash scripts/daic_autodetect.sh

sandbox-probe: ## Probe userns/apptainer/seccomp/cgroup on a compute node -> ~/.benchforge.env
	bash scripts/sandbox_probe.sh

bootstrap: ## ONE COMMAND: setup+probe+autodetect+sandbox-probe+check+stage+smoke
	bash scripts/bootstrap_daic.sh

check: ## Pre-flight: offline vars, scratch, SIFs, sm_120 kernels, rlimit enforcement
	bash scripts/check_env.sh

image: ## Pull the vLLM serving SIFs + build the CPU scoring SIFs (login node)
	bash scripts/pull_image.sh --config $(CONFIG)

# --------------------------- pipeline --------------------------------------
stage: ## Stage model weights + benchmark datasets to scratch (login node, online)
	bash scripts/submit.sh slurm/stage.sbatch $(CONFIG)

plan: ## Enumerate the shard manifest (single source of truth)
	$(PY) plan --config $(CONFIG)

smoke: ## End-to-end offline readiness gate on one small model x tiny slice
	bash scripts/smoke.sh

generate: ## sbatch the GPU GEN backfill array over pending shards (CONC=%8)
	bash scripts/resubmit_pending.sh generate $(CONFIG) $(CONC)

score: ## sbatch the CPU SCORE array over pending shards (CONC=%N)
	bash scripts/resubmit_pending.sh score $(CONFIG) $(CONC)

aggregate: ## Recompute pass@k + bootstrap CI from raw results -> Parquet layout
	bash scripts/submit.sh slurm/aggregate.sbatch $(CONFIG)

publish: ## Assemble + upload the 3 HF repos (login node, online)
	bash scripts/submit.sh slurm/publish.sbatch $(CONFIG)

status: ## Per-stage shard counts done/pending from manifest + markers
	$(PY) status --config $(CONFIG)

verify: ## Audit boundary integrity (done-markers, row-count reconcile, refusals)
	$(PY) verify --config $(CONFIG)

resubmit: ## Re-drive ONE stage's pending shards (STAGE=generate|score)
	bash scripts/resubmit_pending.sh $(STAGE) $(CONFIG) $(CONC)

monitor: ## Compare backfilled GPU-seconds vs floor; recommend qos/nice fallback
	bash scripts/monitor_backfill.sh

# --------------------------- dev (laptop / CI) -----------------------------
test: ## Run the local unit tests (metrics, manifest, sandbox)
	python -m pytest -q tests/

lint: ## Best-effort lint (ruff + shellcheck if present)
	-ruff check benchforge scripts/*.py tests
	-shellcheck scripts/*.sh slurm/*.sbatch

clean: ## Remove caches + build artifacts (NOT scratch outputs)
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info
