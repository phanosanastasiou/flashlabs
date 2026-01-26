# LiveKit Chroma Agent (skeleton)

This is a minimal LiveKit agent that:

- subscribes to a user audio track,
- runs Chroma on GPU,
- publishes the response audio back into the room.

## Setup

Install model dependencies:

```bash
pip install -r requirements.txt
```

Install agent dependencies:

```bash
pip install -r livekit_agent/requirements.txt
```

## Environment

Set LiveKit credentials (LiveKit Cloud or self-hosted):

```bash
export LIVEKIT_URL=wss://YOUR-LIVEKIT-URL
export LIVEKIT_API_KEY=YOUR_KEY
export LIVEKIT_API_SECRET=YOUR_SECRET
```

Optional overrides:

```bash
export CHROMA_MODEL_ID=FlashLabs/Chroma-4B
export CHROMA_PROMPT_AUDIO=example/prompt_audio/scarlett_johansson.wav
export CHROMA_PROMPT_TEXT=example/prompt_text/scarlett_johansson.txt
export CHROMA_SYSTEM_PROMPT="You are Chroma, an advanced virtual human."
export LIVEKIT_PUBLISH_SAMPLE_RATE=48000
export LIVEKIT_FRAME_MS=20
export VAD_SILENCE_MS=300
export MAX_UTTERANCE_MS=15000
export VAD_MODE=2
```

## Run

```bash
python livekit_agent/agent.py
```

## SageMaker bridge (real-time endpoint)

If you deployed a SageMaker endpoint (see `sagemaker/README.md`), run:

```bash
python livekit_agent/agent_sagemaker.py
```

Required environment for SageMaker:

```bash
export AWS_REGION=eu-central-1
export SAGEMAKER_ENDPOINT_NAME=chroma-rt
```

## Notes

- This is a turn-based skeleton: it waits for end-of-utterance, then generates and publishes audio.
- For sub-800ms first audio, update the Chroma generation loop to decode and publish audio chunks incrementally.
