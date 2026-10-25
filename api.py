"""An alternative interface for local use. Run python -m uvicorn api:app."""
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from groq import APIError
from pydantic import BaseModel, Field

import assistant
from settings import MAX_AUDIO_BYTES

app = FastAPI(title="Transformers tutor")


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=80)


def run_request(function, *args):
    try:
        return function(*args)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except APIError as error:
        raise HTTPException(502, "Groq request failed. Check the key, model and quota.") from error
    except RuntimeError as error:
        raise HTTPException(503, str(error)) from error


@app.post("/chat")
def chat(body: Question):
    return run_request(assistant.ask, body.question, body.session_id)


@app.post("/voice")
def voice(file: UploadFile = File(...), session_id: str = Form("", max_length=80)):
    audio = file.file.read(MAX_AUDIO_BYTES + 1)
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "The audio limit is 10 MiB.")
    return run_request(assistant.ask_audio, file.filename or "", audio, session_id or uuid4().hex)
