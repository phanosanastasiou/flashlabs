import base64
import io
import json
import os
from typing import Any, Dict

import numpy as np
import torch
import librosa
import soundfile as sf
from transformers import AutoModelForCausalLM, AutoProcessor

MODEL = None
PROCESSOR = None
PROMPT_TEXT = None
PROMPT_AUDIO_PATH = None
SYSTEM_PROMPT = None

MODEL_ID = os.getenv("CHROMA_MODEL_ID", os.getenv("HF_MODEL_ID", "FlashLabs/Chroma-4B"))
PROMPT_TEXT_PATH = os.getenv("CHROMA_PROMPT_TEXT", "/opt/ml/model/prompt_text.txt")
PROMPT_AUDIO_PATH_ENV = os.getenv("CHROMA_PROMPT_AUDIO", "/opt/ml/model/prompt_audio.wav")
SYSTEM_PROMPT_ENV = os.getenv(
    "CHROMA_SYSTEM_PROMPT",
    "You are Chroma, an advanced virtual human created by the FlashLabs.",
)
INPUT_SAMPLE_RATE = int(os.getenv("CHROMA_INPUT_SAMPLE_RATE", "16000"))
OUTPUT_SAMPLE_RATE = 24000

MAX_NEW_TOKENS = int(os.getenv("CHROMA_MAX_NEW_TOKENS", "150"))
DO_SAMPLE = os.getenv("CHROMA_DO_SAMPLE", "true").lower() == "true"
TEMPERATURE = float(os.getenv("CHROMA_TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("CHROMA_TOP_P", "0.9"))


def model_fn(_model_dir: str):
    global MODEL, PROCESSOR, PROMPT_TEXT, PROMPT_AUDIO_PATH, SYSTEM_PROMPT

    PROMPT_AUDIO_PATH = PROMPT_AUDIO_PATH_ENV
    SYSTEM_PROMPT = SYSTEM_PROMPT_ENV

    if os.path.exists(PROMPT_TEXT_PATH):
        with open(PROMPT_TEXT_PATH, "r", encoding="utf-8") as f:
            PROMPT_TEXT = f.read()
    else:
        PROMPT_TEXT = ""

    MODEL = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        device_map="auto",
    ).eval()
    PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    return MODEL


def _decode_audio(payload: Dict[str, Any]) -> np.ndarray:
    audio_b64 = payload.get("audio_base64")
    if not audio_b64:
        raise ValueError("Missing audio_base64 in request")

    audio_bytes = base64.b64decode(audio_b64)
    wav, _sr = librosa.load(io.BytesIO(audio_bytes), sr=INPUT_SAMPLE_RATE)
    return wav


def input_fn(request_body: str, request_content_type: str) -> Dict[str, Any]:
    if request_content_type != "application/json":
        raise ValueError("Only application/json is supported")

    payload = json.loads(request_body)
    audio = _decode_audio(payload)
    return {
        "audio": audio,
        "params": payload.get("params", {}),
    }


def predict_fn(data: Dict[str, Any], _model) -> Dict[str, Any]:
    if MODEL is None or PROCESSOR is None:
        raise RuntimeError("Model is not loaded")

    audio = data["audio"]
    params = data.get("params", {})

    conversation = [
        [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "audio", "audio": audio}],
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

    max_new_tokens = int(params.get("max_new_tokens", MAX_NEW_TOKENS))
    do_sample = bool(params.get("do_sample", DO_SAMPLE))
    temperature = float(params.get("temperature", TEMPERATURE))
    top_p = float(params.get("top_p", TOP_P))

    with torch.no_grad():
        output = MODEL.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            output_audio=True,
        )

    audio_out = output.audio[0]
    if isinstance(audio_out, list):
        audio_out = audio_out[0]
    if audio_out.ndim > 1:
        audio_out = audio_out[0]

    buf = io.BytesIO()
    sf.write(buf, audio_out.cpu().numpy(), OUTPUT_SAMPLE_RATE, format="WAV")
    return {
        "audio_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "sample_rate": OUTPUT_SAMPLE_RATE,
    }


def output_fn(prediction: Dict[str, Any], content_type: str):
    if content_type != "application/json":
        raise ValueError("Only application/json is supported")
    return json.dumps(prediction)
