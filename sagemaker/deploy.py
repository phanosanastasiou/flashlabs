import os
import time

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel

REGION = os.getenv("AWS_REGION", "eu-central-1")
ROLE_ARN = os.getenv("SAGEMAKER_ROLE_ARN")
ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME", "chroma-rt")
INSTANCE_TYPE = os.getenv("SAGEMAKER_INSTANCE_TYPE", "ml.g5.2xlarge")
INITIAL_INSTANCE_COUNT = int(os.getenv("SAGEMAKER_INITIAL_INSTANCE_COUNT", "1"))

MODEL_ID = os.getenv("CHROMA_MODEL_ID", "FlashLabs/Chroma-4B")
HF_TOKEN = os.getenv("HF_TOKEN", "")

if not ROLE_ARN:
    raise SystemExit("SAGEMAKER_ROLE_ARN is required")

sess = sagemaker.Session(boto_session=boto3.Session(region_name=REGION))

model = HuggingFaceModel(
    env={
        "HF_MODEL_ID": MODEL_ID,
        "HF_TOKEN": HF_TOKEN,
    },
    role=ROLE_ARN,
    transformers_version="5.0",
    pytorch_version="2.2",
    py_version="py310",
    entry_point="inference.py",
    source_dir="sagemaker/code",
    sagemaker_session=sess,
)

print("Deploying endpoint... this can take 10-20 minutes")
predictor = model.deploy(
    initial_instance_count=INITIAL_INSTANCE_COUNT,
    instance_type=INSTANCE_TYPE,
    endpoint_name=ENDPOINT_NAME,
)

print("Endpoint is deploying:", ENDPOINT_NAME)

client = boto3.client("sagemaker", region_name=REGION)
while True:
    desc = client.describe_endpoint(EndpointName=ENDPOINT_NAME)
    status = desc["EndpointStatus"]
    print("Status:", status)
    if status in {"InService", "Failed"}:
        break
    time.sleep(30)

if status != "InService":
    raise SystemExit(f"Endpoint failed: {status}")

print("Endpoint is InService:", ENDPOINT_NAME)
