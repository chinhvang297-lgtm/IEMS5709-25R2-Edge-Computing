import os
import tempfile
import time

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

app = FastAPI(title="Faster Whisper ASR API", version="1.0.0")

MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small.en")
COMPUTE_TYPE = os.environ.get("COMPUTE_TYPE", "int8_float16")
DEVICE = os.environ.get("DEVICE", "cuda")

model = None


@app.on_event("startup")
def load_model():
    global model
    print(f"Loading model: {MODEL_SIZE} on {DEVICE} with {COMPUTE_TYPE}")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
    print("Model loaded successfully.")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_SIZE}


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "faster-whisper",
                "object": "model",
                "owned_by": "faster-whisper",
            }
        ],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    model: str = Form("faster-whisper"),
    language: str = Form(None),
    response_format: str = Form("json"),
):
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        kwargs = {"beam_size": 5}
        if language:
            kwargs["language"] = language

        segments, info = app.state.model.transcribe(tmp_path, **kwargs)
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
                            "id": i,
                            "start": seg.start,
                            "end": seg.end,
                            "text": seg.text.strip(),
                        }
                        for i, seg in enumerate(segments_list)
                    ],
                }
            )

        return JSONResponse({"text": full_text})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.on_event("startup")
def store_model_in_state():
    """Store model reference in app state for endpoint access."""
    pass


# Override: store model in app.state after loading
_original_load = load_model


@app.on_event("startup")
def _sync_model_to_state():
    app.state.model = model
