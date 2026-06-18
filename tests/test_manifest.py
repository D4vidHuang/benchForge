"""Unit tests for the shard manifest: ShardEntry round-trip, plan() determinism,
contiguous shard_id == SLURM_ARRAY_TASK_ID, done-markers, committed cursor, and
row-count reconciliation. Pure stdlib + benchforge — runs anywhere.
"""

from __future__ import annotations

import json

import pytest

from benchforge import manifest as M
from benchforge.manifest import ShardEntry


def _cfg(tmp_path):
    """A minimal, self-contained config dict (NOT loaded from YAML, so no env)."""
    return {
        "run": {"name": "benchforge-test", "seed": 1234},
        "paths": {"scratch": str(tmp_path)},
        "engine": {
            "max_model_len": 16384,
            "gpu_memory_utilization": 0.9,
            "max_num_seqs": 64,
            "templating_mode": "chat",
        },
        "shard": {"target_minutes": 10},
        "models": [{"id": "Org/Model", "revision": "main"}],
        "benchmarks": ["humanevalplus"],
        "benchmarks_config": {"humanevalplus": {"release": "main"}},
    }


def _entry(shard_id=0, shard_class="gen"):
    return ShardEntry(
        shard_id=shard_id,
        model_id="Org/Model",
        model_revision="main",
        benchmark="humanevalplus",
        benchmark_version="main",
        dataset_revision="main",
        scenario="default",
        sample_start=0,
        sample_end=120,
        n_samples=120,
        sampling_profile="greedy",
        max_model_len=16384,
        gpu_memory_utilization=0.9,
        max_num_seqs=64,
        seed=1234,
        templating_mode="chat",
        family="evalplus",
        resume_granularity="sample",
        shard_class=shard_class,
        gen_out="gen/0/samples.jsonl",
        score_out="score/1/results.jsonl",
        status="pending",
    )


# --------------------------------------------------------------------------- #
# ShardEntry round-trip
# --------------------------------------------------------------------------- #
def test_shardentry_roundtrip():
    e = _entry()
    back = ShardEntry.from_json(e.to_json())
    assert back == e


def test_shardentry_to_json_is_sorted_and_parseable():
    e = _entry()
    d = json.loads(e.to_json())
    assert d["shard_id"] == 0 and d["shard_class"] == "gen"
    # key-sorted line -> stable for diffing
    assert e.to_json() == json.dumps(d, sort_keys=True)


# --------------------------------------------------------------------------- #
# plan() determinism + contiguity + gen/score pairing
# --------------------------------------------------------------------------- #
def test_plan_is_deterministic(tmp_path):
    cfg = _cfg(tmp_path)
    a = [e.to_json() for e in M.plan(cfg)]
    b = [e.to_json() for e in M.plan(cfg)]
    assert a == b and len(a) > 0


def test_plan_shard_ids_contiguous(tmp_path):
    entries = M.plan(_cfg(tmp_path))
    ids = [e.shard_id for e in entries]
    assert ids == list(range(len(entries)))


def test_plan_pairs_gen_then_score(tmp_path):
    entries = M.plan(_cfg(tmp_path))
    # humanevalplus = 164 problems, window = 120 -> 2 windows -> 4 shards.
    assert len(entries) == 4
    for e in entries:
        if e.shard_id % 2 == 0:
            assert e.shard_class == "gen"
        else:
            assert e.shard_class == "score"


# --------------------------------------------------------------------------- #
# manifest write/read round-trip
# --------------------------------------------------------------------------- #
def test_manifest_write_read_roundtrip(tmp_path):
    entries = M.plan(_cfg(tmp_path))
    path = tmp_path / "manifest.jsonl"
    M.write_manifest(path, entries)
    read = M.read_manifest(path)
    assert [e.to_json() for e in read] == [e.to_json() for e in entries]


def test_read_manifest_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        M.read_manifest(tmp_path / "nope.jsonl")


# --------------------------------------------------------------------------- #
# done markers + committed cursor
# --------------------------------------------------------------------------- #
def test_done_marker_lifecycle(tmp_path):
    cfg = _cfg(tmp_path)
    assert M.is_done(cfg, "generate", 0) is False
    M.write_done_marker(cfg, "generate", 0)
    assert M.is_done(cfg, "generate", 0) is True
    # unrelated shard / stage still not done
    assert M.is_done(cfg, "score", 0) is False


def test_committed_cursor_roundtrip(tmp_path):
    cfg = _cfg(tmp_path)
    assert M.read_committed(cfg, "generate", 0) == set()
    M.append_committed(cfg, "generate", 0, "k1")
    M.append_committed(cfg, "generate", 0, "k2")
    assert M.read_committed(cfg, "generate", 0) == {"k1", "k2"}


def test_marker_path_rejects_bad_stage(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError):
        M.marker_path(cfg, "bogus", 0)


# --------------------------------------------------------------------------- #
# row-count reconciliation (the generate boundary gate)
# --------------------------------------------------------------------------- #
def test_reconcile_rowcount(tmp_path):
    p = tmp_path / "samples.jsonl"
    p.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(3)), encoding="utf-8")
    assert M.reconcile_rowcount(p, 3) is True
    assert M.reconcile_rowcount(p, 2) is False
    assert M.reconcile_rowcount(p, 4) is False


def test_reconcile_rowcount_missing_file(tmp_path):
    p = tmp_path / "absent.jsonl"
    assert M.reconcile_rowcount(p, 0) is True
    assert M.reconcile_rowcount(p, 1) is False


def test_reconcile_rowcount_ignores_torn_final_line(tmp_path):
    p = tmp_path / "torn.jsonl"
    # two clean rows + a torn (no newline, invalid) trailing write
    p.write_text(json.dumps({"i": 0}) + "\n" + json.dumps({"i": 1}) + "\n" + "{partial", encoding="utf-8")
    assert M.reconcile_rowcount(p, 2) is True
