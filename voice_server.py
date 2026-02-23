import asyncio
import base64
import io
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque

import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoProcessor


REPO_ROOT = Path(__file__).resolve().parent
PROMPT_AUDIO_DIR = REPO_ROOT / "example" / "prompt_audio"
PROMPT_TEXT_DIR = REPO_ROOT / "example" / "prompt_text"
WEB_DIR = REPO_ROOT / "web"
SESSION_DIR = REPO_ROOT / ".runtime_sessions"
SESSION_DIR.mkdir(exist_ok=True)

MAX_HISTORY_TURNS = 2
DEFAULT_MODEL_ID = os.getenv("CHROMA_MODEL_ID", "FlashLabs/Chroma-4B")
DEFAULT_SYSTEM_PROMPT = (
    "You are Chroma, a fast, natural, emotionally intelligent voice assistant. "
    "Reply in conversational speech with short sentences, minimal filler, and direct answers. "
    "If the user interrupts, immediately stop and adapt to the new request."
)


@dataclass
class TurnState:
    user_audio_path: str
    assistant_audio_path: str
    user_transcript: str | None = None


@dataclass
class SessionState:
    session_id: str
    turns: Deque[TurnState] = field(default_factory=lambda: deque(maxlen=MAX_HISTORY_TURNS))


class SessionResponse(BaseModel):
    session_id: str


class ConfigResponse(BaseModel):
    voices: list[str]
    default_voice: str
    default_system_prompt: str


class RespondResponse(BaseModel):
    session_id: str
    voice_name: str
    latency_ms: int
    assistant_audio_duration_ms: int
    audio_mime_type: str = "audio/wav"
    audio_base64: str


class ChromaRuntime:
    def __init__(self, model_id: str):
        if torch.cuda.is_available():
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                trust_remote_code=True,
            )
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.device = self.model.device


app = FastAPI(title="FlashLabs Chroma Voice UI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SESSIONS: dict[str, SessionState] = {}
RUNTIME: ChromaRuntime | None = None
RUNTIME_LOCK = asyncio.Lock()
INFERENCE_LOCK = asyncio.Lock()


def available_voices() -> list[str]:
    if not PROMPT_AUDIO_DIR.exists() or not PROMPT_TEXT_DIR.exists():
        return []

    names = []
    for wav_path in sorted(PROMPT_AUDIO_DIR.glob("*.wav")):
        voice_name = wav_path.stem
        if (PROMPT_TEXT_DIR / f"{voice_name}.txt").exists():
            names.append(voice_name)
    return names


def resolve_voice(voice_name: str) -> tuple[str, str, str]:
    voices = available_voices()
    if not voices:
        raise HTTPException(
            status_code=500,
            detail="No voice prompts found. Expected files in example/prompt_audio and example/prompt_text.",
        )

    target_name = voice_name if voice_name in voices else voices[0]
    prompt_audio_path = str(PROMPT_AUDIO_DIR / f"{target_name}.wav")
    prompt_text_path = PROMPT_TEXT_DIR / f"{target_name}.txt"
    prompt_text = prompt_text_path.read_text(encoding="utf-8").strip()
    return target_name, prompt_audio_path, prompt_text


def normalize_to_wav(source_path: Path, dest_path: Path) -> None:
    audio, _ = librosa.load(str(source_path), sr=16000, mono=True)
    sf.write(str(dest_path), audio.astype(np.float32), 16000, format="WAV", subtype="PCM_16")


def build_conversation(
    session: SessionState,
    system_prompt: str,
    current_user_audio_path: str,
    current_user_transcript: str | None,
) -> list[list[dict]]:
    messages: list[dict] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": system_prompt.strip() or DEFAULT_SYSTEM_PROMPT}],
        }
    ]

    for turn in session.turns:
        user_content = [{"type": "audio", "audio": turn.user_audio_path}]
        if turn.user_transcript:
            user_content.append({"type": "text", "text": turn.user_transcript})
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": [{"type": "audio", "audio": turn.assistant_audio_path}]})

    current_user_content = [{"type": "audio", "audio": current_user_audio_path}]
    if current_user_transcript:
        current_user_content.append({"type": "text", "text": current_user_transcript})
    messages.append({"role": "user", "content": current_user_content})

    return [messages]


def audio_tensor_to_wav_bytes(audio_tensor: torch.Tensor, sample_rate: int = 24000) -> tuple[bytes, int]:
    audio_np = audio_tensor.detach().float().cpu().squeeze().numpy()
    if audio_np.ndim != 1:
        audio_np = np.reshape(audio_np, (-1,))
    audio_np = np.clip(audio_np, -1.0, 1.0)

    wav_buffer = io.BytesIO()
    sf.write(wav_buffer, audio_np, sample_rate, format="WAV", subtype="PCM_16")
    wav_bytes = wav_buffer.getvalue()
    duration_ms = int((len(audio_np) / sample_rate) * 1000)
    return wav_bytes, duration_ms


def run_generation(
    runtime: ChromaRuntime,
    session: SessionState,
    user_audio_path: str,
    user_transcript: str | None,
    prompt_audio_path: str,
    prompt_text: str,
    system_prompt: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> tuple[bytes, int]:
    conversation = build_conversation(
        session=session,
        system_prompt=system_prompt,
        current_user_audio_path=user_audio_path,
        current_user_transcript=user_transcript,
    )

    inputs = runtime.processor(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
        prompt_audio=[prompt_audio_path],
        prompt_text=[prompt_text],
    )
    prepared_inputs = {}
    for key, value in inputs.items():
        prepared_inputs[key] = value.to(runtime.device) if torch.is_tensor(value) else value

    with torch.inference_mode():
        generated = runtime.model.generate(
            **prepared_inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            output_audio=True,
        )

    if hasattr(generated, "audio"):
        audio_tensor = generated.audio[0]
    elif isinstance(generated, list):
        audio_tensor = generated[0]
    else:
        raise RuntimeError("Model generation did not return audio.")

    return audio_tensor_to_wav_bytes(audio_tensor)


async def get_runtime() -> ChromaRuntime:
    global RUNTIME
    if RUNTIME is not None:
        return RUNTIME

    async with RUNTIME_LOCK:
        if RUNTIME is None:
            RUNTIME = await asyncio.to_thread(ChromaRuntime, DEFAULT_MODEL_ID)
    return RUNTIME


def get_or_create_session(session_id: str | None = None) -> SessionState:
    if session_id and session_id in SESSIONS:
        return SESSIONS[session_id]

    new_session_id = session_id or str(uuid.uuid4())
    state = SessionState(session_id=new_session_id)
    SESSIONS[new_session_id] = state
    return state


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "model_id": DEFAULT_MODEL_ID,
        "model_loaded": RUNTIME is not None,
        "active_sessions": len(SESSIONS),
    }


@app.get("/api/config", response_model=ConfigResponse)
def config() -> ConfigResponse:
    voices = available_voices()
    if not voices:
        raise HTTPException(
            status_code=500,
            detail="No voice presets found in example/prompt_audio and example/prompt_text.",
        )
    return ConfigResponse(
        voices=voices,
        default_voice=voices[0],
        default_system_prompt=DEFAULT_SYSTEM_PROMPT,
    )


@app.post("/api/session", response_model=SessionResponse)
def create_session() -> SessionResponse:
    session = get_or_create_session()
    return SessionResponse(session_id=session.session_id)


@app.post("/api/respond", response_model=RespondResponse)
async def respond(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
    voice_name: str = Form(""),
    user_transcript: str = Form(""),
    system_prompt: str = Form(DEFAULT_SYSTEM_PROMPT),
    temperature: float = Form(0.65),
    top_p: float = Form(0.9),
    max_new_tokens: int = Form(96),
) -> RespondResponse:
    if not audio.filename:
        raise HTTPException(status_code=400, detail="Missing audio filename.")

    session = get_or_create_session(session_id)
    safe_temperature = float(min(max(temperature, 0.05), 1.5))
    safe_top_p = float(min(max(top_p, 0.05), 1.0))
    safe_max_tokens = int(min(max(max_new_tokens, 16), 256))

    resolved_voice_name, prompt_audio_path, prompt_text = resolve_voice(voice_name)

    session_path = SESSION_DIR / session.session_id
    session_path.mkdir(parents=True, exist_ok=True)
    turn_id = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"

    original_suffix = Path(audio.filename).suffix or ".webm"
    original_audio_path = session_path / f"user-{turn_id}{original_suffix}"
    normalized_audio_path = session_path / f"user-{turn_id}.wav"
    assistant_audio_path = session_path / f"assistant-{turn_id}.wav"

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio payload is empty.")

    original_audio_path.write_bytes(audio_bytes)
    await asyncio.to_thread(normalize_to_wav, original_audio_path, normalized_audio_path)

    runtime = await get_runtime()
    start = time.perf_counter()
    async with INFERENCE_LOCK:
        assistant_wav_bytes, assistant_audio_duration_ms = await asyncio.to_thread(
            run_generation,
            runtime,
            session,
            str(normalized_audio_path),
            user_transcript.strip() or None,
            prompt_audio_path,
            prompt_text,
            system_prompt,
            safe_temperature,
            safe_top_p,
            safe_max_tokens,
        )
    latency_ms = int((time.perf_counter() - start) * 1000)

    assistant_audio_path.write_bytes(assistant_wav_bytes)
    session.turns.append(
        TurnState(
            user_audio_path=str(normalized_audio_path),
            assistant_audio_path=str(assistant_audio_path),
            user_transcript=user_transcript.strip() or None,
        )
    )

    return RespondResponse(
        session_id=session.session_id,
        voice_name=resolved_voice_name,
        latency_ms=latency_ms,
        assistant_audio_duration_ms=assistant_audio_duration_ms,
        audio_base64=base64.b64encode(assistant_wav_bytes).decode("ascii"),
    )


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("VOICE_WEB_HOST", "127.0.0.1")
    port = int(os.getenv("VOICE_WEB_PORT", "8000"))
    uvicorn.run("voice_server:app", host=host, port=port, reload=False)
