# AGENTS

This file guides automated agents working in this repo.

## Repo overview
- FlashLabs Chroma: multimodal text+audio model with local inference, LiveKit agent, and SageMaker deployment.
- Primary entry points: README.md, sagemaker/README.md, livekit_agent/README.md.

## Key paths
- chroma/: model, processor, generation, and config classes for the HF model.
- sagemaker/: deployment script and inference handler for a real-time endpoint.
- livekit_agent/: LiveKit agent (local GPU) and SageMaker bridge.
- example/: sample notebook and prompt assets.

## Setup
- Python 3.11+.
- Core deps: `pip install -r requirements.txt`.
- LiveKit agent deps: `pip install -r livekit_agent/requirements.txt`.
- SageMaker deploy deps: `pip install sagemaker boto3`.
- Environment: see env.example for required variables and defaults.

## Run
- Local model (GPU): see README.md and example.ipynb for usage.
- Deploy SageMaker endpoint:
  - Set `AWS_REGION`, `SAGEMAKER_ROLE_ARN`, `SAGEMAKER_ENDPOINT_NAME`,
    `SAGEMAKER_INSTANCE_TYPE`, `SAGEMAKER_INITIAL_INSTANCE_COUNT`, `HF_TOKEN`.
  - Run: `python sagemaker/deploy.py`.
- LiveKit local GPU agent: `python livekit_agent/agent.py`.
- LiveKit + SageMaker bridge: `python livekit_agent/agent_sagemaker.py` with
  `AWS_REGION` and `SAGEMAKER_ENDPOINT_NAME` set.

## Notes
- SageMaker inference expects JSON with `audio_base64` (WAV) and optional `params`.
- Default sample rates: input 16 kHz, model output 24 kHz, LiveKit publish 48 kHz.
- Prompt assets default to `example/prompt_audio/` and `example/prompt_text/`.
- If env vars or run instructions change, update env.example and relevant README files.
