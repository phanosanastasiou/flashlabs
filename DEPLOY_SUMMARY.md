# SageMaker Deploy Summary (FlashLabs-Chroma)

Date: 2026-01-27
Repo: FlashLabs-Chroma
Region: eu-central-1

## What we deployed
- Model repo: FlashLabs/Chroma-4B (Hugging Face)
- SageMaker endpoint: chroma-rt
- Instance type: ml.g5.xlarge (quota allowed only 1)
- Container stack (SageMaker Hugging Face):
  - PyTorch: 2.6.0
  - Python: py312
  - Transformers: 5.0.0rc0 (installed via requirements.txt inside the container)

## How we tested inference
We used boto3 to invoke the endpoint with JSON payloads:
- Input format: {"audio_base64": "...", "params": {"max_new_tokens": N, ...}}
- Tests attempted:
  - example/make_taco.wav
  - example/prompt_audio/scarlett_johansson.wav
  - example/short_silence.wav (0.25s silence)
- Expected output: base64 WAV in "audio_base64" with sample_rate=24000

Result: All invocations timed out at the SageMaker real-time endpoint limit.

## What worked
- Endpoint provisioning completed and reached InService.
- Hugging Face gated access issue was resolved after updating HF token permissions.
- Custom inference code (sagemaker/code/inference.py) was used successfully after repack.
- Container installed runtime dependencies from sagemaker/code/requirements.txt.

## What did not work
- Real-time inference timed out (server-side 60s timeout), even for very small inputs.
- Earlier attempts failed due to HF permission errors and Transformers version mismatches.

## Changes made along the way
### Environment and AWS
- Configured AWS SSO login.
- Updated .env:
  - SAGEMAKER_INSTANCE_TYPE=ml.g5.xlarge
  - Added SAGEMAKER_MODEL_DATA (S3 URI for model.tar.gz)

### Deployment script (sagemaker/deploy.py)
- Set supported runtime versions:
  - transformers_version=4.51.3 (SageMaker image)
  - pytorch_version=2.6.0
  - py_version=py312
- Added env to allow trust_remote_code:
  - HF_TRUST_REMOTE_CODE=1
  - TRANSFORMERS_TRUST_REMOTE_CODE=1
- Added server timeout env vars:
  - SAGEMAKER_MODEL_SERVER_TIMEOUT=600
  - MMS_DEFAULT_RESPONSE_TIMEOUT=600
  - TS_DEFAULT_RESPONSE_TIMEOUT=600
- Added model_data to force script-mode inference:
  - SAGEMAKER_MODEL_DATA required (S3 URI to model.tar.gz)
- Workaround for Windows repack temp cleanup errors:
  - Patched sagemaker.utils._tmpdir in deploy.py to ignore PermissionError on cleanup

### Model artifact for script mode
- Created sagemaker/model.tar.gz with:
  - prompt_text.txt
  - prompt_audio.wav
- Uploaded to S3:
  - s3://sagemaker-eu-central-1-640768198749/chroma/model.tar.gz
- Deleted after cleanup to avoid storage charges.

### Requirements changes
- sagemaker/code/requirements.txt:
  - transformers==5.0.0rc0 (needed RopeParameters)
  - torch==2.6.0
  - torchaudio==2.6.0

## Major errors encountered (in order)
- Missing Python package: sagemaker
- sagemaker v3 missing sagemaker.huggingface module
- Unsupported transformers/pytorch/py versions in SageMaker image
- AWS quota error: ml.g5.2xlarge limit = 0
- Endpoint config name collision (chroma-rt)
- HF token 403 (public gated repo access not enabled)
- trust_remote_code required by model repo
- RopeParameters import error (transformers mismatch)
- Real-time invocation timeouts

## Clean-up performed
- Deleted endpoint: chroma-rt
- Deleted endpoint config: chroma-rt
- Deleted model: huggingface-pytorch-inference-2026-01-27-16-27-31-428
- Deleted S3 artifact: s3://sagemaker-eu-central-1-640768198749/chroma/model.tar.gz

## What we need to do for a production-ready deploy
1) Increase GPU quota
   - Request at least ml.g5.2xlarge (or higher) for endpoints.

2) Move off real-time if latency is too high
   - Use SageMaker Async Inference to avoid the 60s hard timeout.
   - Or use batch transform for offline generation.

3) Consider a custom container or LMI/DJL image
   - Build a custom container with transformers>=5, correct model deps, and longer timeouts.
   - Use DJL/LMI or vLLM images to handle larger models more efficiently.

4) Validate model size vs instance
   - g5.xlarge is likely too small/slow for this model.
   - Use g5.2xlarge or larger for reliable real-time responses.

5) Keep HF access steps documented
   - Ensure HF token has public gated repo access and model terms are accepted.

6) Add a test script with configurable timeouts
   - Use botocore Config read_timeout=300+ for client-side testing.
   - Capture CloudWatch logs on failures.
