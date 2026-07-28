"""Control-port surface for self.ai's transcribe-router model management.

self.ai's UI reaches a self-hosted STT backend on two logical surfaces sharing
one port: the OpenAI-compatible *serving* surface (``/v1/audio/transcriptions``)
and a *control* surface its transcribe router drives to list, pull, activate and
delete models — the STT analog of self.llamolotl's ``/api/models`` control port.

self.transcribe previously exposed only the serving surface, so the UI's
transcribe router (which addresses ``{control_base_url}/api/models*``) had no
backend to talk to. This module supplies exactly that control contract:

  * ``GET  /api/models``            — models present on disk and ready to serve,
                                       the active one flagged ``status="loaded"``.
  * ``GET  /api/models/available``  — the pullable catalog (faster-whisper's
                                       known model set).
  * ``POST /api/models/load``       — make a downloaded model the active one.
  * ``POST /api/models/pull``       — download a not-yet-present model, streaming
                                       NDJSON progress.
  * ``POST /api/models/pull/cancel``— best-effort stop of an in-flight pull.
  * ``POST /api/models/delete``     — remove a downloaded model's cache.

The "downloaded-and-ready" set is read straight off the on-disk HuggingFace
cache (a repo counts only once its ``model.bin`` is present), so a partial or
failed pull is never reported as ready — matching the UI router's contract that
the backend's own ``/api/models`` view is the sole source of the ready set.

Single-active-model: exactly one downloaded model carries ``status="loaded"``
(the one resident in ``app.state.model``); the rest are ``"unloaded"``. A load
swaps which model serves without a process restart, mirroring the UI router's
active-model invariant.
"""

import asyncio
import os
import shutil
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# The engine's own size->repo map is the single source of truth for which repo a
# model name resolves to; importing it keeps this control surface in lockstep
# with what ``download_model`` / ``TranscribeModel`` actually fetch.
from self_transcribe.utils import _MODELS as MODEL_REPOS

router = APIRouter(tags=["control"])

# repo_id -> the primary (first-declared) display name for that repo. Several
# names alias one repo ("large" and "large-v3" both -> faster-whisper-large-v3);
# collapsing to one primary name keeps a single listing entry per repo and keeps
# the active-model marker unambiguous (one id, one status).
REPO_TO_PRIMARY: dict[str, str] = {}
for _name, _repo in MODEL_REPOS.items():
    REPO_TO_PRIMARY.setdefault(_repo, _name)


# --------------------------------------------------------------------------- #
# Pure helpers (no request/app state) — unit-testable without a running model.
# --------------------------------------------------------------------------- #

def primary_name(name: str) -> str:
    """Collapse a model name/alias to the primary display name for its repo.

    A raw ``org/repo`` id (or an unknown name) is returned unchanged; a known
    size/alias resolves through the repo map so ``"large"`` and ``"large-v3"``
    both normalize to the one primary name the listing shows.
    """
    if "/" in name:
        return name
    repo = MODEL_REPOS.get(name)
    if repo is None:
        return name
    return REPO_TO_PRIMARY.get(repo, name)


def repo_id_for(name: str) -> Optional[str]:
    """Resolve a model name to its HuggingFace repo id, or None if unknown."""
    if "/" in name:
        return name
    return MODEL_REPOS.get(name)


def repo_cache_dir(model_dir: str, repo_id: str) -> str:
    """The HuggingFace cache directory ``snapshot_download`` writes this repo to."""
    return os.path.join(model_dir, "models--" + repo_id.replace("/", "--"))


def _walk_files(path: str):
    for root, _dirs, files in os.walk(path):
        for f in files:
            yield os.path.join(root, f)


def dir_bytes(path: str) -> int:
    """Total on-disk bytes under ``path`` (0 if absent) — for pull progress."""
    total = 0
    for fp in _walk_files(path):
        try:
            total += os.path.getsize(fp)
        except OSError:
            pass
    return total


def is_complete(model_dir: str, repo_id: str) -> bool:
    """True iff the repo's cache holds a ``model.bin`` — i.e. fully downloaded.

    Gating on ``model.bin`` (the CTranslate2 weights) means a partial or
    in-progress pull — which lands config/tokenizer blobs before the weights —
    is never reported downloaded-and-ready.
    """
    cache = repo_cache_dir(model_dir, repo_id)
    if not os.path.isdir(cache):
        return False
    for fp in _walk_files(cache):
        if os.path.basename(fp) == "model.bin":
            return True
    return False


def _describe(name: str) -> str:
    """A short human-readable catalog description for a model name."""
    lang = "English-only" if name.endswith(".en") else "multilingual"
    kind = "distilled " if name.startswith("distil-") else ""
    if "turbo" in name:
        kind = "turbo "
    return f"Whisper {name} ({kind}{lang})".replace("( ", "(")


def downloaded_models(model_dir: str, active: Optional[str]) -> list[dict]:
    """The downloaded-and-ready models, active one flagged ``status='loaded'``.

    One entry per cached repo (deduped to its primary name). Exactly the model
    named by ``active`` carries ``"loaded"``; every other downloaded model is
    ``"unloaded"`` — the single-active-model shape the UI router resolves its
    active marker from.
    """
    out: list[dict] = []
    for repo, primary in REPO_TO_PRIMARY.items():
        if is_complete(model_dir, repo):
            out.append(
                {
                    "id": primary,
                    "name": primary,
                    "status": "loaded" if primary == active else "unloaded",
                }
            )
    return out


def available_catalog() -> list[dict]:
    """The full pullable catalog — one entry per known model (primary names)."""
    out: list[dict] = []
    seen: set[str] = set()
    for repo, primary in REPO_TO_PRIMARY.items():
        if primary in seen:
            continue
        seen.add(primary)
        out.append({"id": primary, "name": primary, "description": _describe(primary)})
    return out


# --------------------------------------------------------------------------- #
# Model construction — shared with main.py's lifespan.
# --------------------------------------------------------------------------- #

def resolve_device_compute() -> tuple[str, str]:
    """Pick (device, compute_type): CUDA float16 when available, else CPU int8.

    Uses ``get_cuda_device_count()`` — a DETERMINISTIC count of usable CUDA
    devices — rather than ``get_supported_compute_types("cuda")``. The latter is
    non-deterministic across calls in one process: its first invocation on a
    driverless node throws (→ CPU) but every later invocation returns a static
    capability list (→ "cuda"). That made a runtime model load probe "cuda" and
    build a GPU model that dies with "CUDA driver version is insufficient", even
    though startup had correctly resolved CPU. The device count is 0 on a
    driverless node on every call, so startup and runtime loads agree.

    Callers should still resolve ONCE and cache (``app.state.device``); this
    detector is now safe to call more than once, but caching avoids re-probing.
    """
    import ctranslate2

    device = "cpu"
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            device = "cuda"
    except Exception:
        device = "cpu"
    default_compute = "float16" if device == "cuda" else "int8"
    return device, os.getenv("WHISPER_COMPUTE_TYPE", default_compute)


def build_model(name: str, model_dir: str, device: str, compute_type: str):
    """Construct a TranscribeModel for ``name`` (blocking — run off the loop).

    ``device`` / ``compute_type`` are resolved ONCE by the caller and passed in.
    This is deliberate: ``resolve_device_compute`` calls
    ``ctranslate2.get_supported_compute_types("cuda")``, whose first invocation
    on a driverless node throws (→ CPU) but whose *second* invocation returns a
    static capability list (→ "cuda"). Resolving inside here as well as in the
    caller meant two probes — the caller logged "cpu" while the model was built
    for "cuda", which then died with "CUDA driver version is insufficient". One
    probe, one resolved device, passed everywhere.
    """
    from self_transcribe import TranscribeModel

    return TranscribeModel(
        name, device=device, compute_type=compute_type, download_root=model_dir
    )


# --------------------------------------------------------------------------- #
# Request bodies.
# --------------------------------------------------------------------------- #

class ModelRef(BaseModel):
    """A model reference the UI router sends under ``model`` / ``id`` / ``name``.

    The router keys pull/cancel/delete under both ``id`` and ``name`` and load
    under ``model``; accepting all three and resolving to the first present keeps
    this backend agnostic to which the caller used.
    """

    model: Optional[str] = None
    id: Optional[str] = None
    name: Optional[str] = None

    # ``model`` sits in pydantic v2's protected ``model_`` namespace.
    model_config = {"protected_namespaces": ()}

    def resolve(self) -> str:
        value = self.model or self.id or self.name
        if not value:
            raise HTTPException(status_code=400, detail="no model id supplied")
        return value


# --------------------------------------------------------------------------- #
# Read routes.
# --------------------------------------------------------------------------- #

@router.get("/api/models")
async def list_downloaded(request: Request):
    """List downloaded-and-ready models (active one flagged ``loaded``)."""
    model_dir = request.app.state.model_dir
    active = getattr(request.app.state, "active_model", None)
    return {"models": downloaded_models(model_dir, active)}


@router.get("/api/models/available")
async def list_available():
    """List the pullable catalog of known models."""
    return {"models": available_catalog()}


# --------------------------------------------------------------------------- #
# Active-model swap.
# --------------------------------------------------------------------------- #

@router.post("/api/models/load")
async def load_model(ref: ModelRef, request: Request):
    """Make a downloaded model the active one that serves transcription.

    Only a downloaded-and-ready model may be loaded (an un-pulled model is a
    404). The swap replaces ``app.state.model`` in place — no process restart —
    so subsequent ``/v1/audio/transcriptions`` requests are served by it.
    """
    name = primary_name(ref.resolve())
    repo = repo_id_for(name)
    if repo is None:
        raise HTTPException(status_code=404, detail=f"unknown model {name!r}")

    model_dir = request.app.state.model_dir
    if not is_complete(model_dir, repo):
        raise HTTPException(
            status_code=404,
            detail=f"model {name!r} is not downloaded; pull it before loading",
        )

    # Reuse the device resolved ONCE at startup — never re-probe at runtime
    # (see resolve_device_compute's note on the non-deterministic legacy probe).
    device = request.app.state.device
    compute_type = request.app.state.compute_type
    async with request.app.state.model_lock:
        model = await asyncio.to_thread(
            build_model, name, model_dir, device, compute_type
        )
        request.app.state.model = model
        request.app.state.active_model = name

    return {"model": name, "status": "active"}


# --------------------------------------------------------------------------- #
# Pull (streaming) + cancel.
# --------------------------------------------------------------------------- #

def _pull_line(**fields) -> bytes:
    import json

    return (json.dumps(fields) + "\n").encode("utf-8")


async def _pull_stream(request: Request, name: str, repo: str):
    """Download ``name`` in a worker thread, streaming NDJSON progress.

    Emits an initial ``pulling`` event, periodic ``pulling`` heartbeats carrying
    the bytes-on-disk so far, then exactly one terminal event: ``success`` on a
    completed download, ``error`` on failure, or ``cancelled`` if a cancel was
    requested.

    Cancellation is best-effort: HuggingFace's ``snapshot_download`` is not
    cleanly interruptible mid-file, so a cancel stops the *stream* and reports
    ``cancelled`` while the underlying thread may still finish the file in the
    background. The pull is only ever reported ``success`` when the weights land,
    and the ``/api/models`` view (gated on ``model.bin``) remains the sole source
    of the ready set, so a cancel never leaves a half-model presented as ready
    until the download genuinely completes.
    """
    from self_transcribe.utils import download_model

    model_dir = request.app.state.model_dir
    cache = repo_cache_dir(model_dir, repo)
    state = {"cancelled": False}
    request.app.state.pulls[name] = state

    yield _pull_line(id=name, status="pulling", message=f"downloading {repo}")

    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(
        None, lambda: download_model(name, cache_dir=model_dir)
    )

    try:
        while not fut.done():
            if state["cancelled"]:
                yield _pull_line(id=name, status="cancelled", cancelled=True,
                                 message="pull cancelled")
                return
            yield _pull_line(id=name, status="pulling", completed=dir_bytes(cache))
            await asyncio.sleep(1.5)

        exc = fut.exception()
        if exc is not None:
            yield _pull_line(id=name, status="error", error=str(exc))
            return
        if state["cancelled"]:
            yield _pull_line(id=name, status="cancelled", cancelled=True,
                             message="pull cancelled")
            return
        yield _pull_line(id=name, status="success", done=True,
                         completed=dir_bytes(cache))
    finally:
        request.app.state.pulls.pop(name, None)


@router.post("/api/models/pull")
async def pull_model(ref: ModelRef, request: Request):
    """Pull a model into the backend, streaming NDJSON progress events."""
    name = primary_name(ref.resolve())
    repo = repo_id_for(name)
    if repo is None:
        raise HTTPException(status_code=404, detail=f"unknown model {name!r}")

    return StreamingResponse(
        _pull_stream(request, name, repo),
        media_type="application/x-ndjson",
    )


@router.post("/api/models/pull/cancel")
async def cancel_pull(ref: ModelRef, request: Request):
    """Request cancellation of an in-flight pull (best-effort; see _pull_stream)."""
    name = primary_name(ref.resolve())
    state = request.app.state.pulls.get(name)
    if state is None:
        return {"id": name, "status": "not_pulling"}
    state["cancelled"] = True
    return {"id": name, "status": "cancelling"}


# --------------------------------------------------------------------------- #
# Delete.
# --------------------------------------------------------------------------- #

@router.post("/api/models/delete")
async def delete_model(ref: ModelRef, request: Request):
    """Delete a downloaded model's cache, reclaiming its storage.

    Refuses to delete the currently-active model (409) — it must be swapped away
    first. The UI router enforces the same invariant before calling here; this is
    defense-in-depth so the resident serving model can never be pulled out from
    under a live request.
    """
    name = primary_name(ref.resolve())
    repo = repo_id_for(name)
    if repo is None:
        raise HTTPException(status_code=404, detail=f"unknown model {name!r}")

    if name == getattr(request.app.state, "active_model", None):
        raise HTTPException(
            status_code=409,
            detail=f"model {name!r} is active; swap to another model before deleting",
        )

    model_dir = request.app.state.model_dir
    cache = repo_cache_dir(model_dir, repo)
    async with request.app.state.model_lock:
        if os.path.isdir(cache):
            shutil.rmtree(cache, ignore_errors=True)

    return {"id": name, "status": "deleted"}
