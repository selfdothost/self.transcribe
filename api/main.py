import asyncio
import os
import tempfile
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from api.auth import require_scope
from api.control import build_model, primary_name, resolve_device_compute
from api.control import router as control_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_name = os.getenv("WHISPER_MODEL", "base")
    model_dir = os.getenv("WHISPER_MODEL_DIR", "/models")

    device, compute_type = resolve_device_compute()

    # Control-surface state (see api/control.py): the model cache dir, which
    # model is currently resident/serving (the single "loaded" one), the
    # in-flight-pull registry, a lock serializing load/delete mutations against
    # the resident model, and the resolved (device, compute_type) — cached here
    # so a runtime /api/models/load reuses the SAME device the startup resolved
    # (never re-probing), keeping load consistent with the resident model.
    app.state.model_dir = model_dir
    app.state.active_model = primary_name(model_name)
    app.state.pulls = {}
    app.state.model_lock = asyncio.Lock()
    app.state.device = device
    app.state.compute_type = compute_type

    print(f"Loading model '{model_name}' on {device} with {compute_type}...")
    app.state.model = build_model(model_name, model_dir, device, compute_type)
    print("Model loaded.")
    yield


app = FastAPI(title="self.transcribe STT", lifespan=lifespan)

# /api/* control surface the self.ai UI transcribe router drives (list, pull,
# load, delete). Separate from the /v1 OpenAI-compatible serving surface below.
#
# NOT ticket-gated yet: this surface landed (!7) after the auth branch was cut,
# so it is still open while /v1/audio/transcriptions below is gated. Tracked as
# a follow-up — self.ai's transcribe router would need to attach a ticket to its
# control calls in the same change.
app.include_router(control_router)

# Ticket-gated (self.ai#25, generalizing self.llamolotl#12's shipped
# mechanism — see api/auth.py). Request-size cap below is a separate,
# complementary control, not a substitute for the auth check.
MAX_UPLOAD_BYTES = int(os.getenv("WHISPER_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
    _ticket_claims: dict = Depends(require_scope("audio:transcribe")),
):
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        size = 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"file exceeds {MAX_UPLOAD_BYTES} byte limit",
                )
            tmp.write(chunk)
        tmp.close()

        kwargs = {
            "beam_size": 5,
            "vad_filter": True,
        }
        if language:
            kwargs["language"] = language
        if temperature > 0:
            kwargs["temperature"] = temperature

        segments, info = app.state.model.transcribe(tmp.name, **kwargs)
        segments_list = list(segments)
        full_text = " ".join(seg.text.strip() for seg in segments_list)

        if response_format == "verbose_json":
            return JSONResponse(
                {
                    "text": full_text,
                    "language": info.language,
                    "duration": info.duration,
                    "segments": [
                        {
                            "id": seg.id,
                            "start": seg.start,
                            "end": seg.end,
                            "text": seg.text.strip(),
                        }
                        for seg in segments_list
                    ],
                }
            )
        elif response_format == "text":
            # PlainTextResponse, not JSONResponse: JSONResponse ALWAYS
            # JSON-encodes its content, and overriding media_type only changes
            # the label on it. That shipped a quoted, backslash-escaped body
            # under a text/plain header, so `r.text` handed callers
            # '"hello, world"' instead of 'hello, world' -- with a 200 and the
            # right content-type, so nothing failed loudly.
            return PlainTextResponse(full_text)
        else:
            return JSONResponse({"text": full_text})

    except HTTPException:
        # Re-raise untouched. HTTPException IS an Exception, so without this the
        # generic handler below caught the 413 raised by the upload-size guard
        # above and re-raised it as a 500, flattening the real status into the
        # detail string ("413: file exceeds ... byte limit"). A client that sent
        # too large a file was told the SERVER failed -- 413 is retriable after
        # shrinking, 500 reads as "not your fault, try later" -- so anything
        # branching on status took the wrong path. This also protects every
        # HTTPException the handler grows in future, not just this one.
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp.name)
