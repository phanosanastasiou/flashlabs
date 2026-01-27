# Repo vs main branch summary

Date: 2026-01-27
Current branch: Self-host
Main branch: main

## High-level difference (Self-host vs main)
Main only contains a small README update, while Self-host adds the LiveKit agent and SageMaker deployment flow for Chroma. In practice, that means main has no SageMaker or LiveKit integration code, and Self-host does.

## Files added on Self-host (not present on main)
- env.example
- livekit_agent/.gitignore
- livekit_agent/README.md
- livekit_agent/agent.py
- livekit_agent/agent_sagemaker.py
- livekit_agent/requirements.txt
- sagemaker/README.md
- sagemaker/code/inference.py
- sagemaker/code/requirements.txt
- sagemaker/deploy.py

## Local changes in this workspace (uncommitted)
Modified:
- sagemaker/deploy.py
- sagemaker/code/requirements.txt

Untracked (local artifacts / notes):
- AGENTS.md
- DEPLOY_SUMMARY.md
- example/short_silence.wav
- sagemaker/model.tar.gz
- sagemaker/model_artifacts/

Local config (not tracked in git):
- .env updated with SAGEMAKER_INSTANCE_TYPE and SAGEMAKER_MODEL_DATA

## Deployment-enabling changes we made
### sagemaker/deploy.py
- Added support for SAGEMAKER_MODEL_DATA (S3 URI) and made it required.
- Enabled trust_remote_code for Hugging Face:
  - HF_TRUST_REMOTE_CODE=1
  - TRANSFORMERS_TRUST_REMOTE_CODE=1
- Increased model server timeouts:
  - SAGEMAKER_MODEL_SERVER_TIMEOUT=600
  - MMS_DEFAULT_RESPONSE_TIMEOUT=600
  - TS_DEFAULT_RESPONSE_TIMEOUT=600
- Adjusted runtime versions to match supported SageMaker images:
  - transformers_version=4.51.3
  - pytorch_version=2.6.0
  - py_version=py312
- Added a Windows-safe temp-dir cleanup workaround for the model repack step.

### sagemaker/code/requirements.txt
- Pinned runtime deps to align with the SageMaker image while still supporting the model:
  - transformers==5.0.0rc0 (needed RopeParameters)
  - torch==2.6.0
  - torchaudio==2.6.0

### Model artifact for script mode
- Created a lightweight model artifact with prompt files only:
  - sagemaker/model.tar.gz containing prompt_text.txt and prompt_audio.wav
- Uploaded to S3 and set SAGEMAKER_MODEL_DATA to that URI (later deleted from S3).

## Notes
- The Self-host branch already contained the SageMaker and LiveKit integration; the edits above were needed to make the SageMaker deployment viable in this environment and to satisfy model runtime requirements.
