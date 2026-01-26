import asyncio
import base64
import io
import json
import logging
import os
from typing import List

import boto3
import numpy as np
import soundfile as sf
import torchaudio
import webrtcvad
from livekit import rtc
from livekit.agents import AgentServer, AutoSubscribe, JobContext, JobProcess, cli

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_SAMPLE_RATE = int(os.getenv("CHROMA_INPUT_SAMPLE_RATE", "16000"))
PUBLISH_SAMPLE_RATE = int(os.getenv("LIVEKIT_PUBLISH_SAMPLE_RATE", "48000"))
FRAME_MS = int(os.getenv("LIVEKIT_FRAME_MS", "20"))
VAD_SILENCE_MS = int(os.getenv("VAD_SILENCE_MS", "300"))
MAX_UTTERANCE_MS = int(os.getenv("MAX_UTTERANCE_MS", "15000"))
VAD_MODE = int(os.getenv("VAD_MODE", "2"))

SILENCE_FRAMES = max(1, VAD_SILENCE_MS // FRAME_MS)
MAX_UTTERANCE_FRAMES = max(1, MAX_UTTERANCE_MS // FRAME_MS)
SAMPLES_PER_CHANNEL = int(PUBLISH_SAMPLE_RATE * FRAME_MS / 1000)

AWS_REGION = os.getenv("AWS_REGION", "eu-central-1")
SAGEMAKER_ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME", "chroma-rt")

MAX_NEW_TOKENS = int(os.getenv("CHROMA_MAX_NEW_TOKENS", "150"))
DO_SAMPLE = os.getenv("CHROMA_DO_SAMPLE", "true").lower() == "true"
TEMPERATURE = float(os.getenv("CHROMA_TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("CHROMA_TOP_P", "0.9"))

CLIENT = None


def _get_client():
    global CLIENT
    if CLIENT is None:
        CLIENT = boto3.client("sagemaker-runtime", region_name=AWS_REGION)
    return CLIENT


def _encode_wav(pcm_float: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, pcm_float, INPUT_SAMPLE_RATE, format="WAV")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _invoke_endpoint_sync(pcm_float: np.ndarray) -> np.ndarray:
    client = _get_client()
    payload = {
        "audio_base64": _encode_wav(pcm_float),
        "params": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "do_sample": DO_SAMPLE,
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
        },
    }
    response = client.invoke_endpoint(
        EndpointName=SAGEMAKER_ENDPOINT_NAME,
        ContentType="application/json",
        Body=json.dumps(payload).encode("utf-8"),
    )
    body = response["Body"].read()
    data = json.loads(body)
    audio_b64 = data["audio_base64"]
    audio_bytes = base64.b64decode(audio_b64)
    audio, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != PUBLISH_SAMPLE_RATE:
        audio = torchaudio.functional.resample(
            torch_from_np(audio), sr, PUBLISH_SAMPLE_RATE
        ).numpy()
    return audio


def torch_from_np(arr: np.ndarray):
    import torch

    return torch.from_numpy(arr)


async def invoke_endpoint(pcm_float: np.ndarray) -> np.ndarray:
    return await asyncio.to_thread(_invoke_endpoint_sync, pcm_float)


async def publish_audio(source: rtc.AudioSource, audio: np.ndarray) -> None:
    samples = (np.clip(audio, -1, 1) * 32767.0).astype(np.int16)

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
        audio = await invoke_endpoint(audio_float)
        await publish_audio(source, audio)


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
    _get_client()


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
