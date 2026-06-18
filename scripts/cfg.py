#!/usr/bin/env python
"""ops-side READ-ONLY config reader for shell scripts (sbatch / *.sh / Makefile).

Usage:
    python scripts/cfg.py <config.yaml> <dotted.key> [default]

Examples:
    python scripts/cfg.py configs/default.yaml run.name            -> benchforge_v1
    python scripts/cfg.py configs/default.yaml engine.image        -> nvcr.io/nvidia/vllm:25.09-py3
    python scripts/cfg.py configs/smoke.yaml   compute.gpu_qos     -> long
    python scripts/cfg.py configs/default.yaml benchmarks          -> humanevalplus,mbppplus,livecodebench,cruxeval

Behaviour:
  * PREFERS benchforge.config.load_config(path) (the contracted reader:
    env-interpolated, deep-merged onto configs/default.yaml, plus
    apply_env_overrides folding in ~/.benchforge.env compute.*), so what the
    shell sees is byte-for-byte what the Python pipeline sees.
  * FALLS BACK to a self-contained YAML deep-merge + ${ENV}/${ENV:-default}
    interpolation when benchforge is not importable yet (e.g. very early in an
    sbatch, before `source scripts/activate_env.sh`). This mirrors preCal's
    standalone cfg.py so the ops layer can read config without the package.
  * Prints the resolved scalar to stdout (lists -> comma-joined, bools ->
    true/false). No side effects.

All real work goes through `python -m benchforge.cli`; this is shell glue ONLY.
"""
import os
import re
import sys

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _interp(val):
    if isinstance(val, str):
        def sub(m):
            name, default = m.group(1), m.group(2)
            return os.environ.get(name, default if default is not None else "")
        return _ENV_RE.sub(sub, val)
    if isinstance(val, list):
        return [_interp(v) for v in val]
    if isinstance(val, dict):
        return {k: _interp(v) for k, v in val.items()}
    return val


def _deep_merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml(path):
    try:
        import yaml
    except ImportError:  # pragma: no cover
        sys.stderr.write("scripts/cfg.py: PyYAML not installed; activate the benchforge env first.\n")
        sys.exit(2)
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _load_via_benchforge(cfg_path):
    """Return the merged+interpolated+env-overridden cfg via the package, or None."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    try:
        from benchforge.config import load_config, apply_env_overrides
    except Exception:
        return None
    try:
        cfg = load_config(cfg_path)
        cfg = apply_env_overrides(cfg)
        return cfg
    except Exception as e:  # pragma: no cover - fall back to standalone loader
        sys.stderr.write(f"scripts/cfg.py: benchforge.config failed ({e!r}); using standalone loader\n")
        return None


def _load_standalone(cfg_path):
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_path = os.path.join(repo_root, "configs", "default.yaml")
    merged = {}
    if os.path.exists(base_path):
        merged = _load_yaml(base_path)
    if os.path.abspath(cfg_path) != os.path.abspath(base_path):
        merged = _deep_merge(merged, _load_yaml(cfg_path))
    return _interp(merged)


def main():
    if len(sys.argv) < 3:
        sys.stderr.write(__doc__)
        sys.exit(2)
    cfg_path, dotted = sys.argv[1], sys.argv[2]
    default = sys.argv[3] if len(sys.argv) > 3 else None

    merged = _load_via_benchforge(cfg_path)
    if merged is None:
        merged = _load_standalone(cfg_path)

    node = merged
    for part in dotted.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            if default is not None:
                print(default)
                return
            sys.stderr.write(f"scripts/cfg.py: key '{dotted}' not found in {cfg_path}\n")
            sys.exit(1)

    node = _interp(node)
    if isinstance(node, list):
        print(",".join(str(x) for x in node))
    elif isinstance(node, bool):
        print("true" if node else "false")
    else:
        print(node)


if __name__ == "__main__":
    main()
