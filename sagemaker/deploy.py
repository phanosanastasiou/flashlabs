import os
import time
import contextlib
import tempfile
import shutil

import boto3
import sagemaker
from sagemaker import utils as sm_utils
from sagemaker.huggingface import HuggingFaceModel


# Work around Windows temp-dir cleanup issues during model repack
@contextlib.contextmanager
def _tmpdir_no_cleanup(directory=None):
    tmp = tempfile.mkdtemp(dir=directory)
    try:
        yield tmp
    finally:
        try:
            shutil.rmtree(tmp)
        except PermissionError:
            pass


sm_utils._tmpdir = _tmpdir_no_cleanup

REGION = os.getenv("AWS_REGION", "eu-central-1")
ROLE_ARN = os.getenv("SAGEMAKER_ROLE_ARN")
ENDPOINT_NAME = os.getenv("SAGEMAKER_ENDPOINT_NAME", "chroma-rt")
INSTANCE_TYPE = os.getenv("SAGEMAKER_INSTANCE_TYPE", "ml.g5.2xlarge")
INITIAL_INSTANCE_COUNT = int(os.getenv("SAGEMAKER_INITIAL_INSTANCE_COUNT", "1"))
MODEL_DATA = os.getenv("SAGEMAKER_MODEL_DATA")

MODEL_ID = os.getenv("CHROMA_MODEL_ID", "FlashLabs/Chroma-4B")
HF_TOKEN = os.getenv("HF_TOKEN", "")

if not ROLE_ARN:
    raise SystemExit("SAGEMAKER_ROLE_ARN is required")
if not MODEL_DATA:
    raise SystemExit("SAGEMAKER_MODEL_DATA is required (S3 URI to model.tar.gz)")

sess = sagemaker.Session(boto_session=boto3.Session(region_name=REGION))

model = HuggingFaceModel(
    env={
        "HF_MODEL_ID": MODEL_ID,
        "HF_TOKEN": HF_TOKEN,
        # Allow loading models with custom code from the Hub
        "HF_TRUST_REMOTE_CODE": "1",
        "TRANSFORMERS_TRUST_REMOTE_CODE": "1",
        # Increase model server response timeout (seconds)
        "SAGEMAKER_MODEL_SERVER_TIMEOUT": "600",
        "MMS_DEFAULT_RESPONSE_TIMEOUT": "600",
        "TS_DEFAULT_RESPONSE_TIMEOUT": "600",
    },
    role=ROLE_ARN,
    model_data=MODEL_DATA,
    transformers_version="4.51.3",
    pytorch_version="2.6.0",
    py_version="py312",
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
