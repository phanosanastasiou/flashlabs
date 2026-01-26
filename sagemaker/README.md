# SageMaker Real-Time Endpoint (Chroma)

This deploys a SageMaker real-time endpoint that loads Chroma from Hugging Face and serves WAV audio responses.

## Prereqs
- AWS account + credentials configured
- Hugging Face model access accepted

## Install

```bash
pip install sagemaker boto3
```

## Environment

```bash
export AWS_REGION=eu-central-1
export SAGEMAKER_ROLE_ARN=arn:aws:iam::<account-id>:role/<role-name>
export SAGEMAKER_ENDPOINT_NAME=chroma-rt
export SAGEMAKER_INSTANCE_TYPE=ml.g5.2xlarge
export SAGEMAKER_INITIAL_INSTANCE_COUNT=1
export HF_TOKEN=YOUR_HF_TOKEN
```

## Deploy

```bash
python sagemaker/deploy.py
```

## LiveKit agent bridge

Use `livekit_agent/agent_sagemaker.py` to connect LiveKit to the endpoint.
