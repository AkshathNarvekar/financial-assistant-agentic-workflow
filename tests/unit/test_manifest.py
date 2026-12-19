"""Run manifest and replay comparison. Offline, synthetic data, nothing under data/runs."""

from __future__ import annotations

import json
import subprocess
from datetime import date

import pytest

from mirofish.core import manifest as mf
from mirofish.core.config import Config
from mirofish.core.orchestrator import Orchestrator
from mirofish.governance import replay

AS_OF = date(2024, 6, 28)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    base = tmp_path_factory.mktemp("manifest_runs")
    c = Config()
    c.offline = True
    c.settings.setdefault("run", {})["artifact_dir"] = str(base / "runs")
    c.settings.setdefault("storage", {})["feature_dir"] = str(base / "features")
    c.settings["run"]["persist_run_artifact"] = True
    return c


@pytest.fixture(scope="module")
def two_runs(cfg):
    orch = Orchestrator(cfg)
    return orch.run_sync(as_of=AS_OF, offline=True), orch.run_sync(as_of=AS_OF, offline=True)


def _artifact(cfg, ctx):
    return cfg.path("run.artifact_dir", "./data/runs") / f"{ctx.run_id}.json"


# -- the files ---------------------------------------------------------------------
def test_manifest_is_written_next_to_the_artifact_and_linked_from_its_summary(cfg, two_runs):
    ctx = two_runs[0]
    art = _artifact(cfg, ctx)
    man_path = art.with_name(f"{ctx.run_id}.manifest.json")
    assert art.exists() and man_path.exists()
    artifact = json.loads(art.read_text(encoding="utf-8"))
    entry = artifact["summary"]["manifest"]
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert entry == {"file": man_path.name, "manifest_hash": manifest["manifest_hash"]}
    assert next(iter(artifact)) == "summary"                  # the dashboard reads the head of the file


def test_manifest_contents(cfg, two_runs):
    ctx = two_runs[0]
    m = mf.load_manifest(_artifact(cfg, ctx).with_name(f"{ctx.run_id}.manifest.json"))
    assert m["run_id"] == ctx.run_id and m["as_of"] == "2024-06-28" and m["offline"] is True
    assert m["event"] is None and m["scope_key"] is None
    assert set(m["code"]) == {"commit", "dirty", "branch"}
    assert set(m["config_sha256"]) == set(mf.CONFIG_FILES)
    for rel in ("config/events.yaml", "config/dag.yaml", "config/agents.yaml", "config/settings.yaml"):
        assert len(m["config_sha256"][rel]) == 64
    assert {"local_history", "panel_cache"} <= set(m["price_sources"])
    assert m["environment"]["python"] and "pandas" in m["environment"]["libraries"]
    assert "impact_validation" in m["random_seeds"]
    assert set(m["agent_output_sha256"]) == set(ctx.succeeded)
    assert all(len(h) == 64 for h in m["agent_output_sha256"].values())
    assert mf.verify_manifest(m)


def test_a_hand_edited_manifest_no_longer_verifies(cfg, two_runs):
    ctx = two_runs[0]
    m = mf.load_manifest(_artifact(cfg, ctx).with_name(f"{ctx.run_id}.manifest.json"))
    m["offline"] = False
    assert not mf.verify_manifest(m)
    assert not mf.verify_manifest({k: v for k, v in m.items() if k != "manifest_hash"})


def test_event_and_scope_key_are_recorded_when_present(config, run_context):
    run_context.scope_key = "stock:HDFCBANK"
    m = mf.build_manifest(run_context, config)
    assert m["scope_key"] == "stock:HDFCBANK"
    del run_context.scope_key
    assert mf.build_manifest(run_context, config)["scope_key"] is None      # attribute is optional


# -- helpers --------------------------------------------------------------------------
def test_canonical_hash_ignores_produced_at_and_the_run_id():
    a = {"x": 1, "produced_at": "t1", "nested": {"produced_at": "t2", "p": "f_run_A.parquet"}}
    b = {"x": 1, "produced_at": "t9", "nested": {"produced_at": "t3", "p": "f_run_B.parquet"}}
    assert mf.output_hash(a, "run_A") == mf.output_hash(b, "run_B")
    assert mf.output_hash(a) != mf.output_hash(b)            # without the run id the paths differ
    assert mf.output_hash({"x": 1}) != mf.output_hash({"x": 2})
    assert mf.canonical_json({"b": 1, "a": 2}) == mf.canonical_json({"a": 2, "b": 1})


def test_price_digest_uses_names_sizes_and_mtimes_not_contents(tmp_path):
    d = tmp_path / "prices"
    d.mkdir()
    (d / "A.csv").write_text("x" * 10)
    first = mf._dir_digest(d)
    assert first["n_files"] == 1 and first["total_bytes"] == 10 and first["exists"]
    assert mf._dir_digest(d)["digest"] == first["digest"]                    # stable
    (d / "B.csv").write_text("y")
    assert mf._dir_digest(d)["digest"] != first["digest"]
    assert mf._dir_digest(tmp_path / "nope")["exists"] is False


def test_git_absent_is_tolerated(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", boom)
    assert mf.git_info(tmp_path) == {"commit": None, "dirty": None, "branch": None}


# -- replay ---------------------------------------------------------------------------------
def test_two_offline_runs_of_the_same_inputs_have_equal_agent_output_hashes(two_runs):
    a, b = two_runs
    assert a.run_id != b.run_id
    cmp = replay.compare_hashes(a, b)
    assert cmp["equal"], cmp["different"]
    assert replay.same_outputs(a, b) and len(cmp["matching"]) == len(a.succeeded) >= 20


def test_a_different_as_of_changes_the_hashes(cfg, two_runs):
    other = Orchestrator(cfg).run_sync(as_of=date(2024, 6, 27), offline=True)
    cmp = replay.compare_hashes(two_runs[0], other)
    assert not cmp["equal"] and cmp["different"]


def test_replay_from_a_manifest_reproduces_the_hashes(cfg, two_runs):
    ctx = two_runs[0]
    path = _artifact(cfg, ctx).with_name(f"{ctx.run_id}.manifest.json")
    out = replay.replay_manifest(path, cfg)
    assert out["manifest_intact"] and out["comparison"]["equal"]
    assert replay.hashes_of(path) == replay.hashes_of(ctx)
