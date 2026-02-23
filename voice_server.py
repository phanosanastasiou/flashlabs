import asyncio
import base64
import io
import logging
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque

import librosa
import numpy as np
import av
import audioread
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

MAX_HISTORY_TURNS = int(os.getenv("CHROMA_HISTORY_TURNS", "0"))
DEFAULT_MODEL_ID = os.getenv("CHROMA_MODEL_ID", "FlashLabs/Chroma-4B")
DEFAULT_DTYPE = os.getenv("CHROMA_DTYPE", "bfloat16").lower()
DEFAULT_SYSTEM_PROMPT = (
    "You are Chroma, a fast, natural, emotionally intelligent voice assistant. "
    "Reply in conversational speech with one short sentence by default, minimal filler, and direct answers. "
    "If the user interrupts, immediately stop and adapt to the new request."
)
LOGGER = logging.getLogger("voice_server")
logging.basicConfig(level=logging.INFO)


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
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        selected_dtype = dtype_map.get(DEFAULT_DTYPE, torch.bfloat16)
        load_kwargs = {
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
            "dtype": selected_dtype,
        }
        if torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"

        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **load_kwargs,
            )
        except Exception:
            # Conservative fallback for environments where the selected dtype is unsupported.
            LOGGER.exception("Model load failed with dtype=%s. Retrying with float32.", DEFAULT_DTYPE)
            fallback_kwargs = {
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
                "dtype": torch.float32,
            }
            if torch.cuda.is_available():
                fallback_kwargs["device_map"] = "auto"
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                **fallback_kwargs,
            )
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.device = self.model.device
        self.compute_dtype = next(self.model.parameters()).dtype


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


def _decode_audio_with_av(source_path: Path, target_sr: int) -> np.ndarray:
    chunks: list[np.ndarray] = []
    with av.open(str(source_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise RuntimeError(f"No audio stream found in {source_path.name}")

        stream = audio_streams[0]
        resampler = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                arr = out.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32))

        # Flush buffered samples from resampler.
        for out in resampler.resample(None):
            arr = out.to_ndarray()
            if arr.ndim == 2:
                arr = arr[0]
            chunks.append(arr.astype(np.float32))

    if not chunks:
        raise RuntimeError(f"Audio decode returned no samples for {source_path.name}")
    return np.concatenate(chunks, axis=0)


def _decode_audio_with_audioread_ffmpeg(source_path: Path, target_sr: int) -> np.ndarray:
    # Secondary fallback when PyAV rejects a malformed container header.
    with audioread.ffdec.FFmpegAudioFile(str(source_path)) as fh:
        audio, _ = librosa.load(fh, sr=target_sr, mono=True)
    if audio.size == 0:
        raise RuntimeError(f"audioread decode returned no samples for {source_path.name}")
    return audio.astype(np.float32)


def normalize_to_wav(source_path: Path, dest_path: Path) -> None:
    target_sr = 16000
    browser_container_exts = {".webm", ".m4a", ".mp4", ".aac", ".ogg"}
    suffix = source_path.suffix.lower()

    if suffix in browser_container_exts:
        # Browser mic recordings are often opus/aac inside containers.
        # Decode these with PyAV first to avoid librosa/soundfile warnings.
        try:
            audio = _decode_audio_with_av(source_path, target_sr)
        except Exception as av_err:
            LOGGER.warning("av decode failed for %s, falling back to audioread/ffmpeg: %s", source_path.name, av_err)
            audio = _decode_audio_with_audioread_ffmpeg(source_path, target_sr)
    else:
        try:
            # librosa works well for wav/mp3/flac when codecs are available.
            audio, _ = librosa.load(str(source_path), sr=target_sr, mono=True)
        except Exception as librosa_err:
            LOGGER.warning("librosa decode failed for %s, falling back to av: %s", source_path.name, librosa_err)
            audio = _decode_audio_with_av(source_path, target_sr)

    if audio.size == 0:
        raise RuntimeError(f"Decoded empty audio payload from {source_path.name}")
    sf.write(str(dest_path), audio.astype(np.float32), target_sr, format="WAV", subtype="PCM_16")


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
        if torch.is_tensor(value):
            if value.is_floating_point():
                prepared_inputs[key] = value.to(runtime.device, dtype=runtime.compute_dtype)
            else:
                prepared_inputs[key] = value.to(runtime.device)
        else:
            prepared_inputs[key] = value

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
            LOGGER.info("Loading model %s ...", DEFAULT_MODEL_ID)
            RUNTIME = await asyncio.to_thread(ChromaRuntime, DEFAULT_MODEL_ID)
            LOGGER.info("Model ready on device %s", RUNTIME.device)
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
    max_new_tokens: int = Form(48),
) -> RespondResponse:
    try:
        if not audio.filename:
            raise HTTPException(status_code=400, detail="Missing audio filename.")

        session = get_or_create_session(session_id)
        safe_temperature = float(min(max(temperature, 0.05), 1.5))
        safe_top_p = float(min(max(top_p, 0.05), 1.0))
        safe_max_tokens = int(min(max(max_new_tokens, 12), 128))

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
        try:
            await asyncio.to_thread(normalize_to_wav, original_audio_path, normalized_audio_path)
        except Exception as decode_exc:
            raise HTTPException(status_code=400, detail=f"audio decode failed: {decode_exc}") from decode_exc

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
    except HTTPException:
        raise
    except Exception as exc:
        LOGGER.exception("Respond failed")
        raise HTTPException(status_code=500, detail=f"respond failed: {exc}") from exc


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("VOICE_WEB_HOST", "127.0.0.1")
    port = int(os.getenv("VOICE_WEB_PORT", "8000"))
    uvicorn.run("voice_server:app", host=host, port=port, reload=False)
