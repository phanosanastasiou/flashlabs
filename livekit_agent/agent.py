import asyncio
import logging
import os
from pathlib import Path
from typing import List

import numpy as np
import torch
import torchaudio
import webrtcvad
from livekit import rtc
from livekit.agents import AgentServer, AutoSubscribe, JobContext, JobProcess, cli
from transformers import AutoModelForCausalLM, AutoProcessor

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = os.getenv("CHROMA_MODEL_ID", "FlashLabs/Chroma-4B")
PROMPT_AUDIO_PATH = os.getenv(
    "CHROMA_PROMPT_AUDIO",
    str(REPO_ROOT / "example" / "prompt_audio" / "scarlett_johansson.wav"),
)
PROMPT_TEXT_PATH = os.getenv(
    "CHROMA_PROMPT_TEXT",
    str(REPO_ROOT / "example" / "prompt_text" / "scarlett_johansson.txt"),
)
SYSTEM_PROMPT = os.getenv(
    "CHROMA_SYSTEM_PROMPT",
    "You are Chroma, an advanced virtual human created by the FlashLabs.",
)

INPUT_SAMPLE_RATE = int(os.getenv("CHROMA_INPUT_SAMPLE_RATE", "16000"))
MODEL_SAMPLE_RATE = 24000
PUBLISH_SAMPLE_RATE = int(os.getenv("LIVEKIT_PUBLISH_SAMPLE_RATE", "48000"))
FRAME_MS = int(os.getenv("LIVEKIT_FRAME_MS", "20"))
VAD_SILENCE_MS = int(os.getenv("VAD_SILENCE_MS", "300"))
MAX_UTTERANCE_MS = int(os.getenv("MAX_UTTERANCE_MS", "15000"))
VAD_MODE = int(os.getenv("VAD_MODE", "2"))

MAX_NEW_TOKENS = int(os.getenv("CHROMA_MAX_NEW_TOKENS", "150"))
DO_SAMPLE = os.getenv("CHROMA_DO_SAMPLE", "true").lower() == "true"
TEMPERATURE = float(os.getenv("CHROMA_TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("CHROMA_TOP_P", "0.9"))

SILENCE_FRAMES = max(1, VAD_SILENCE_MS // FRAME_MS)
MAX_UTTERANCE_FRAMES = max(1, MAX_UTTERANCE_MS // FRAME_MS)
SAMPLES_PER_CHANNEL = int(PUBLISH_SAMPLE_RATE * FRAME_MS / 1000)

MODEL = None
PROCESSOR = None
PROMPT_TEXT = None


def load_model() -> None:
    global MODEL, PROCESSOR, PROMPT_TEXT
    if MODEL is not None and PROCESSOR is not None and PROMPT_TEXT is not None:
        return

    prompt_text_path = Path(PROMPT_TEXT_PATH)
    prompt_audio_path = Path(PROMPT_AUDIO_PATH)
    if not prompt_text_path.exists():
        raise FileNotFoundError(f"Prompt text not found: {prompt_text_path}")
    if not prompt_audio_path.exists():
        raise FileNotFoundError(f"Prompt audio not found: {prompt_audio_path}")

    PROMPT_TEXT = prompt_text_path.read_text(encoding="utf-8")
    MODEL = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        device_map="auto",
    ).eval()
    PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)


def _run_chroma_sync(audio_float: np.ndarray) -> torch.Tensor:
    if MODEL is None or PROCESSOR is None or PROMPT_TEXT is None:
        load_model()

    conversation = [
        [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "audio", "audio": audio_float}],
            },
        ]
    ]

    inputs = PROCESSOR(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
        prompt_audio=[PROMPT_AUDIO_PATH],
        prompt_text=[PROMPT_TEXT],
    )
    inputs = {k: v.to(MODEL.device) for k, v in inputs.items()}

    with torch.no_grad():
        output = MODEL.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=DO_SAMPLE,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            output_audio=True,
        )

    audio = output.audio[0]
    if isinstance(audio, list):
        audio = audio[0]
    if audio.ndim > 1:
        audio = audio[0]
    return audio.detach().cpu()


async def run_chroma(audio_float: np.ndarray) -> torch.Tensor:
    return await asyncio.to_thread(_run_chroma_sync, audio_float)


async def publish_audio(source: rtc.AudioSource, audio: torch.Tensor, sample_rate: int) -> None:
    audio = audio.float().cpu()
    if audio.ndim > 1:
        audio = audio[0]

    if sample_rate != PUBLISH_SAMPLE_RATE:
        audio = torchaudio.functional.resample(
            audio.unsqueeze(0), sample_rate, PUBLISH_SAMPLE_RATE
        ).squeeze(0)

    samples = (audio.clamp(-1, 1) * 32767.0).to(torch.int16).numpy()

    for i in range(0, len(samples), SAMPLES_PER_CHANNEL):
        chunk = samples[i : i + SAMPLES_PER_CHANNEL]
        if len(chunk) < SAMPLES_PER_CHANNEL:
            chunk = np.pad(chunk, (0, SAMPLES_PER_CHANNEL - len(chunk)))

        frame = rtc.AudioFrame.create(PUBLISH_SAMPLE_RATE, 1, SAMPLES_PER_CHANNEL)
        frame_data = np.frombuffer(frame.data, dtype=np.int16)
        frame_data[:] = chunk
        await source.capture_frame(frame)
        await asyncio.sleep(FRAME_MS / 1000.0)


async def process_utterance(
    frames: List[bytes],
    source: rtc.AudioSource,
    publish_lock: asyncio.Lock,
) -> None:
    if not frames:
        return

    pcm = np.frombuffer(b"".join(frames), dtype=np.int16)
    audio_float = pcm.astype(np.float32) / 32768.0

    async with publish_lock:
        audio = await run_chroma(audio_float)
        await publish_audio(source, audio, MODEL_SAMPLE_RATE)


async def handle_track(
    track: rtc.Track,
    source: rtc.AudioSource,
    publish_lock: asyncio.Lock,
) -> None:
    vad = webrtcvad.Vad(VAD_MODE)
    stream = rtc.AudioStream.from_track(
        track=track,
        sample_rate=INPUT_SAMPLE_RATE,
        num_channels=1,
        frame_size_ms=FRAME_MS,
    )

    frames: List[bytes] = []
    silence_frames = 0

    try:
        async for event in stream:
            frame = event.frame
            pcm_bytes = bytes(frame.data)

            is_speech = vad.is_speech(pcm_bytes, INPUT_SAMPLE_RATE)
            if is_speech:
                frames.append(pcm_bytes)
                silence_frames = 0
            else:
                if frames:
                    frames.append(pcm_bytes)
                    silence_frames += 1

            if frames and (silence_frames >= SILENCE_FRAMES or len(frames) >= MAX_UTTERANCE_FRAMES):
                await process_utterance(frames, source, publish_lock)
                frames = []
                silence_frames = 0

        if frames:
            await process_utterance(frames, source, publish_lock)
    finally:
        await stream.aclose()


server = AgentServer()


def prewarm(_proc: JobProcess) -> None:
    load_model()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    logging.info("Connecting to room %s", ctx.room.name)
    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)

    source = rtc.AudioSource(PUBLISH_SAMPLE_RATE, 1)
    track = rtc.LocalAudioTrack.create_audio_track("chroma", source)
    options = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
    await ctx.agent.publish_track(track, options)

    publish_lock = asyncio.Lock()

    @ctx.room.on("track_subscribed")
    def on_track_subscribed(track: rtc.Track, _publication, participant):
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        if participant is not None and participant.identity == ctx.room.local_participant.identity:
            return

        logging.info("Subscribed to audio track from %s", participant.identity if participant else "unknown")
        asyncio.create_task(handle_track(track, source, publish_lock))

    await asyncio.Event().wait()


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    cli.run_app(server)


if __name__ == "__main__":
    main()
