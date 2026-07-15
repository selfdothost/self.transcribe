import os
import tempfile
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    import ctranslate2
    from self_transcribe import TranscribeModel

    model_name = os.getenv("WHISPER_MODEL", "base")
    model_dir = os.getenv("WHISPER_MODEL_DIR", "/models")

    try:
        ctranslate2.get_supported_compute_types("cuda")
        device = "cuda"
    except Exception:
        device = "cpu"

    default_compute = "float16" if device == "cuda" else "int8"
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", default_compute)

    print(f"Loading model '{model_name}' on {device} with {compute_type}...")
    app.state.model = TranscribeModel(
        model_name,
        device=device,
        compute_type=compute_type,
        download_root=model_dir,
    )
    print("Model loaded.")
    yield


app = FastAPI(title="self.transcribe STT", lifespan=lifespan)

# No auth on this endpoint yet — deferred to the yard-wide ticket-based
# service-mesh auth project (self.ai#25). This is just the request-size cap.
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
            return JSONResponse(content=full_text, media_type="text/plain")
        else:
            return JSONResponse({"text": full_text})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp.name)
