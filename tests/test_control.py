"""Unit tests for the /api/* control surface's pure helpers.

Hermetic: no model download, no network, no running FastAPI app. The
model-cache scan is exercised against a fabricated directory tree so the
downloaded/complete logic is verified without a real snapshot.
"""

import os

import pytest

from api import control


# --- name / repo resolution ------------------------------------------------

def test_primary_name_collapses_aliases():
    # "large" and "large-v3" both map to faster-whisper-large-v3; the primary is
    # the first-declared name, "large-v3".
    assert control.primary_name("large-v3") == "large-v3"
    assert control.primary_name("large") == "large-v3"
    # "turbo" aliases "large-v3-turbo".
    assert control.primary_name("turbo") == "large-v3-turbo"


def test_primary_name_passthrough():
    # A raw org/repo id and an unknown name are returned unchanged.
    assert control.primary_name("Systran/faster-whisper-base") == "Systran/faster-whisper-base"
    assert control.primary_name("not-a-model") == "not-a-model"


def test_repo_id_for():
    assert control.repo_id_for("base") == "Systran/faster-whisper-base"
    assert control.repo_id_for("acme/custom-model") == "acme/custom-model"
    assert control.repo_id_for("not-a-model") is None


def test_repo_cache_dir_format():
    d = control.repo_cache_dir("/models", "Systran/faster-whisper-base")
    assert d == os.path.join("/models", "models--Systran--faster-whisper-base")


# --- on-disk cache scan ----------------------------------------------------

def _make_snapshot(model_dir, repo_id, *, with_model_bin: bool):
    """Fabricate an HF-cache snapshot for repo_id under model_dir."""
    cache = control.repo_cache_dir(model_dir, repo_id)
    snap = os.path.join(cache, "snapshots", "abc123")
    os.makedirs(snap, exist_ok=True)
    with open(os.path.join(snap, "config.json"), "w") as f:
        f.write("{}")
    if with_model_bin:
        with open(os.path.join(snap, "model.bin"), "wb") as f:
            f.write(b"\x00" * 2048)
    return cache


def test_is_complete_requires_model_bin(tmp_path):
    md = str(tmp_path)
    repo = "Systran/faster-whisper-base"
    # No cache at all.
    assert control.is_complete(md, repo) is False
    # Config present but weights not yet -> not complete (a partial pull).
    _make_snapshot(md, repo, with_model_bin=False)
    assert control.is_complete(md, repo) is False
    # Weights present -> complete.
    _make_snapshot(md, repo, with_model_bin=True)
    assert control.is_complete(md, repo) is True


def test_dir_bytes(tmp_path):
    md = str(tmp_path)
    repo = "Systran/faster-whisper-base"
    assert control.dir_bytes(control.repo_cache_dir(md, repo)) == 0
    _make_snapshot(md, repo, with_model_bin=True)
    assert control.dir_bytes(control.repo_cache_dir(md, repo)) >= 2048


def test_downloaded_models_flags_active(tmp_path):
    md = str(tmp_path)
    _make_snapshot(md, "Systran/faster-whisper-base", with_model_bin=True)
    _make_snapshot(md, "Systran/faster-whisper-tiny", with_model_bin=True)
    # A partial repo must not appear as downloaded.
    _make_snapshot(md, "Systran/faster-whisper-small", with_model_bin=False)

    listing = control.downloaded_models(md, active="base")
    by_id = {e["id"]: e for e in listing}

    assert set(by_id) == {"base", "tiny"}
    assert by_id["base"]["status"] == "loaded"
    assert by_id["tiny"]["status"] == "unloaded"


def test_downloaded_models_empty(tmp_path):
    assert control.downloaded_models(str(tmp_path), active=None) == []


# --- catalog ---------------------------------------------------------------

def test_available_catalog_deduped_and_populated():
    catalog = control.available_catalog()
    ids = [e["id"] for e in catalog]
    assert "base" in ids and "tiny" in ids
    # One entry per repo: the "large" alias collapses into "large-v3".
    assert "large" not in ids
    assert "large-v3" in ids
    # No duplicate ids.
    assert len(ids) == len(set(ids))
    # Every entry carries a description.
    assert all(e.get("description") for e in catalog)


# --- request body resolution ----------------------------------------------

def test_modelref_resolve_precedence():
    assert control.ModelRef(model="a", id="b", name="c").resolve() == "a"
    assert control.ModelRef(id="b", name="c").resolve() == "b"
    assert control.ModelRef(name="c").resolve() == "c"


def test_modelref_resolve_empty_raises():
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        control.ModelRef().resolve()
