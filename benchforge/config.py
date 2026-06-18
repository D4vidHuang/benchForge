"""Config loader for benchForge: dict-based, env-interpolated, deep-merged.

Contract (pinned; other modules + scripts/cfg.py mirror this exactly):

  * ``load_config(path) -> dict``
      Load ``configs/default.yaml`` as the base, deep-merge the requested YAML
      ON TOP of it (override wins), then perform ``${ENV_VAR}`` interpolation on
      every string value AT LOAD TIME. Returns a plain nested dict (NOT a
      dataclass) so callers index it with :func:`cfg_get`. Passing the default
      file itself is a no-op merge.
  * ``cfg_get(cfg, "dotted.key", default=None) -> value``
      Safe nested lookup by dotted path; returns ``default`` if any segment is
      missing.
  * ``apply_env_overrides(cfg) -> cfg``
      Fold per-user ``~/.benchforge.env`` overrides into ``cfg["compute"].*``.
      The env file is the same shell-sourceable file the sbatch layer reads;
      here we parse its ``BENCHFORGE_*`` compute knobs and write them onto the
      config dict so Python and the ops shells never diverge.

Deliberately stdlib + PyYAML only (no torch/vllm/datasets) so the config layer
imports and validates anywhere — laptop, login node, CI.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

try:  # PyYAML is a hard dep (requirements.txt) but guard for a crisp message.
    import yaml
except Exception as exc:  # pragma: no cover - import guard
    raise ImportError(
        "PyYAML is required to load benchForge configs (`pip install pyyaml`)."
    ) from exc


# --------------------------------------------------------------------------- #
# Locating configs/default.yaml
# --------------------------------------------------------------------------- #
# The base config lives at <repo_root>/configs/default.yaml. This module is
# <repo_root>/benchforge/config.py, so the repo root is two parents up.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _REPO_ROOT / "configs" / "default.yaml"


def default_config_path() -> Path:
    """Absolute path to the shipped configs/default.yaml (the merge base)."""
    return _DEFAULT_CONFIG


# --------------------------------------------------------------------------- #
# ${ENV_VAR} interpolation
# --------------------------------------------------------------------------- #
# Supports ${VAR} and ${VAR:-fallback}. Matches scripts/cfg.py's regex so the
# Python loader and the shell reader interpolate identically.
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _interpolate_env(value: Any) -> Any:
    """Recursively expand ``${VAR}`` / ``${VAR:-fallback}`` in string values.

    An unset variable WITHOUT a ``:-fallback`` raises a clear error rather than
    silently expanding to the empty string: nearly every benchForge path keys
    off ``${BENCHFORGE_SCRATCH}`` and a silent empty value would write the run
    directory to the filesystem root. With a ``:-fallback`` the fallback is used.
    """
    if isinstance(value, str):

        def _sub(match: "re.Match[str]") -> str:
            name, fallback = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if fallback is not None:
                return fallback
            raise KeyError(
                f"Config references environment variable ${{{name}}} which is "
                f"not set and has no ':-fallback'. Export it (e.g. "
                f"BENCHFORGE_SCRATCH) before running, or source "
                f"scripts/activate_env.sh."
            )

        return _ENV_PATTERN.sub(_sub, value)
    if isinstance(value, list):
        return [_interpolate_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _interpolate_env(v) for k, v in value.items()}
    return value


# --------------------------------------------------------------------------- #
# Deep merge
# --------------------------------------------------------------------------- #
def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (override wins).

    Dicts merge key-by-key; every other type (including lists) is REPLACED
    wholesale by the override — e.g. a config that sets ``models: [...]`` fully
    replaces the default list rather than concatenating, which is the intended
    semantics for a smoke/subset config.
    """
    out = dict(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def _load_yaml(path: "str | os.PathLike[str]") -> Dict[str, Any]:
    """Read a YAML file into a dict; '{}' for empty; type-check the top level."""
    with open(path, "r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Config file {path} must contain a YAML mapping at top level.")
    return loaded


# --------------------------------------------------------------------------- #
# Public loader
# --------------------------------------------------------------------------- #
def load_config(path: "str | os.PathLike[str]") -> Dict[str, Any]:
    """Load + env-interpolate a benchForge config, merged onto configs/default.yaml.

    Steps:
      1. Read configs/default.yaml as the base (if present — it is shipped).
      2. Deep-merge the requested ``path`` on top (override wins). Passing the
         default file itself is a harmless self-merge.
      3. Interpolate ``${ENV_VAR}`` / ``${ENV_VAR:-fallback}`` across all strings
         AT LOAD TIME so every returned path/value is concrete.

    Returns a plain nested dict. Index it with :func:`cfg_get`. Fold per-user
    compute overrides afterward with :func:`apply_env_overrides`.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}")

    merged: Dict[str, Any] = {}
    if _DEFAULT_CONFIG.exists():
        merged = _load_yaml(_DEFAULT_CONFIG)
    # Avoid double-loading when the caller passes default.yaml itself.
    if os.path.abspath(path) != os.path.abspath(str(_DEFAULT_CONFIG)):
        merged = _deep_merge(merged, _load_yaml(path))

    return _interpolate_env(merged)


# --------------------------------------------------------------------------- #
# Dotted-key accessor
# --------------------------------------------------------------------------- #
def cfg_get(cfg: Dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Return ``cfg["a"]["b"]["c"]`` for ``dotted_key="a.b.c"``, else ``default``.

    Any missing segment (or a non-dict encountered mid-path) yields ``default``
    rather than raising, so callers can read optional keys without try/except.
    """
    node: Any = cfg
    for part in dotted_key.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return default
    return node


# --------------------------------------------------------------------------- #
# Per-user compute overrides (~/.benchforge.env -> cfg["compute"].*)
# --------------------------------------------------------------------------- #
# Maps BENCHFORGE_* env vars (set in ~/.benchforge.env, also sourced by the
# sbatch layer) onto the compute.* config keys they override. This is the
# single Python-side fold that keeps the config and the ops shells in agreement
# about partition / gres / qos / nice / time / sandbox mode after the DAIC
# autodetect + sandbox probe have written real values. Probe-resolved knobs only;
# scratch/HF/SIF paths are handled by ${ENV} interpolation in load_config.
_COMPUTE_ENV_MAP: Dict[str, str] = {
    "BENCHFORGE_GPU_PARTITION": "gpu_partition",
    "BENCHFORGE_CPU_PARTITION": "cpu_partition",
    "BENCHFORGE_GRES": "gres",
    "BENCHFORGE_CONSTRAINT": "constraint",
    "BENCHFORGE_ACCOUNT": "account",
    "BENCHFORGE_GPU_QOS": "gpu_qos",
    "BENCHFORGE_CPU_QOS": "cpu_qos",
    "BENCHFORGE_NICE": "nice",
    "BENCHFORGE_GPU_TIME": "gpu_time",
    "BENCHFORGE_SANDBOX_MODE": "sandbox_mode",
}

# compute.* keys that are numeric in the config schema; coerced from the string
# env value so downstream consumers get an int, not "1000000".
_COMPUTE_INT_KEYS = {"nice"}


def _read_env_file(path: "str | os.PathLike[str]") -> Dict[str, str]:
    """Parse a shell-style ``KEY=VALUE`` env file into a dict (no shell exec).

    Tolerates: blank lines, ``#`` comments, a leading ``export``, and single or
    double quotes around the value. This is a lexical parse — it does NOT expand
    nested ``$REFS`` or run any shell — so reading an untrusted-ish dotfile is
    side-effect free. Lines we cannot parse are skipped.
    """
    out: Dict[str, str] = {}
    p = Path(path)
    if not p.exists():
        return out
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        # Strip a single matching pair of surrounding quotes.
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            out[key] = val
    return out


def _benchforge_env_path() -> Path:
    """Resolve the per-user env file path (~/.benchforge.env), HOME-respecting."""
    return Path(os.environ.get("HOME", str(Path.home()))) / ".benchforge.env"


def apply_env_overrides(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Fold per-user ``~/.benchforge.env`` compute knobs into ``cfg["compute"]``.

    Mutates AND returns ``cfg`` (callers commonly write
    ``cfg = apply_env_overrides(cfg)``). Resolution precedence, lowest to
    highest: config file value < ``~/.benchforge.env`` value < a value already
    exported in the live process environment. The live env wins because the
    sbatch layer exports the probe results right before launching, and those are
    the most current truth.

    Only the ``compute.*`` knobs in ``_COMPUTE_ENV_MAP`` are folded; nothing else
    in the config is touched. Numeric keys (``compute.nice``) are coerced to int.
    """
    compute = cfg.get("compute")
    if not isinstance(compute, dict):
        compute = {}
        cfg["compute"] = compute

    file_vals = _read_env_file(_benchforge_env_path())

    for env_name, cfg_key in _COMPUTE_ENV_MAP.items():
        # Live process env beats the dotfile beats the existing config value.
        value: Optional[str] = None
        if env_name in os.environ:
            value = os.environ[env_name]
        elif env_name in file_vals:
            value = file_vals[env_name]
        if value is None:
            continue
        if cfg_key in _COMPUTE_INT_KEYS:
            try:
                compute[cfg_key] = int(value)
            except ValueError:
                # Leave a non-numeric override as a string rather than crash;
                # the sbatch layer validates it, and a bad value is visible.
                compute[cfg_key] = value
        else:
            compute[cfg_key] = value

    return cfg
