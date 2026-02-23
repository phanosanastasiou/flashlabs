import os
import asyncio
import time
import modal
import torch
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Create the Modal app
app = modal.App("flashlabs-chroma-voice-agent")

# --- Define the environment image ---
# We use CUDA runtime 12.1 or higher for PyTorch + Flash Attention compatibility
# We install dependencies via pip
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.4.0",
        "torchvision",
        "torchaudio",
        "transformers>=4.44.0",
        "accelerate>=0.26.0",
        "einops",
        "soundfile",
        # LiveKit SDKs
        "livekit>=0.11.0",
        "livekit-api>=0.7.0",
        "livekit-agents>=0.11.0",
        "livekit-plugins-silero>=0.7.0", # Fast VAD
        "python-dotenv",
    )
    # Pre-download the model at build time into the container image
    # We pass the Hugging Face token as a secret so we can access restricted models if needed.
    .run_commands(
        "python -c 'import os; from huggingface_hub import snapshot_download; snapshot_download(\"FlashLabs/Chroma-4B\", token=os.environ.get(\"HF_TOKEN\"), ignore_patterns=[\"*.ckpt\", \"*.bin\", \"*.h5\"])'",
        secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})]
    )
)

# Modal Secrets for Environment Variables
secrets = [
    modal.Secret.from_dict({
        "LIVEKIT_URL": os.environ.get("LIVEKIT_URL", ""),
        "LIVEKIT_API_KEY": os.environ.get("LIVEKIT_API_KEY", ""),
        "LIVEKIT_API_SECRET": os.environ.get("LIVEKIT_API_SECRET", "")
    }),
]

@app.cls(
    image=image,
    gpu="A10G", # 24GB VRAM required for 4B model + strong decoding speed
    secrets=secrets,
    # High concurrency per container since Python asyncio will handle the I/O, 
    # but the GPU is the bottleneck. VLLM or dynamic batching could be added later.
    allow_concurrent_inputs=2, 
    timeout=1800, # Max session time
    keep_warm=1, # OPTIMIZATION 1: Keep at least 1 GPU warm 24/7 to eliminate 10s cold starts.
)
class ChromaVoiceAgent:
    @modal.enter()
    def setup_model(self):
        """
        OPTIMIZATION 2: Load the model once when the container boots,
        not when the user joins the room.
        """
        from transformers import AutoModelForCausalLM, AutoProcessor
        print("LOADING CHROMA...")
        # device_map="auto" puts it on GPU. bfloat16 saves VRAM while keeping quality.
        self.model = AutoModelForCausalLM.from_pretrained(
            "FlashLabs/Chroma-4B", 
            trust_remote_code=True, 
            device_map="auto",
            torch_dtype=torch.bfloat16 
        )
        self.processor = AutoProcessor.from_pretrained(
            "FlashLabs/Chroma-4B", 
            trust_remote_code=True
        )
        self.device = self.model.device
        print(f"CHROMA LOADED on {self.device}")

        # Construct basic system prompt
        self.system_prompt = (
            "You are Chroma, an advanced virtual human created by FlashLabs. "
            "You possess the ability to understand auditory inputs and generate both text and speech. "
            "Keep your responses extremely short and concise, like a real conversational partner."
        )

    @modal.method()
    async def run_livekit_worker(self, env_vars: dict):
        """
        This is the main loop that binds the LiveKit worker.
        """
        # Inject the secrets into the local os.environ for LiveKit SDK
        for k, v in env_vars.items():
            os.environ[k] = v

        from livekit.agents import cli, JobContext, JobProcess, WorkerOptions
        from livekit.plugins import silero
        from livekit import rtc

        async def entrypoint(ctx: JobContext):
            # Connect to room
            await ctx.connect()
            print(f"Agent connected to room: {ctx.room.name}")
            
            # Setup tracks
            audio_source = rtc.AudioSource(24000, 1) # Mimi codec uses 24kHz
            audio_track = rtc.LocalAudioTrack.create_audio_track("agent-mic", audio_source)
            options = rtc.TrackPublishOptions()
            options.source = rtc.TrackSource.SOURCE_MICROPHONE
            await ctx.room.local_participant.publish_track(audio_track, options)

            vad = silero.VAD.load() # Fast local VAD
            user_pcm_buffer = []

            # We will use an asyncio Queue to manage the speech segments
            import queue
            speech_queue = asyncio.Queue()
            
            # This task processes speech segments pushed to the queue
            async def process_speech_queue():
                while True:
                    # Wait for a fully buffered audio segment
                    audio_segment = await speech_queue.get()
                    print("Received chunk of speech from VAD. Processing...")
                    
                    # Offload to another thread so we don't block the asyncio PING/PONG of LiveKit
                    audio_np = await asyncio.to_thread(run_inference_blocking, audio_segment)
                    
                    # Convert numpy array back to required LiveKit track frame format 
                    # (raw bytes, 24kHz, 1 channel).
                    frame_bytes = audio_np.tobytes()
                    audio_frame = rtc.AudioFrame(
                        data=frame_bytes,
                        sample_rate=24000,
                        num_channels=1,
                        samples_per_channel=len(audio_np)
                    )
                    
                    # Push it back to the user via the AI audio track!
                    await audio_source.capture_frame(audio_frame)
                    speech_queue.task_done()
                    print("Sent AI voice response to user.")

            # Start the background task
            asyncio.create_task(process_speech_queue())

            @ctx.room.on("track_subscribed")
            def on_track_subscribed(track: rtc.Track, publication: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant):
                if track.kind == rtc.TrackKind.KIND_AUDIO:
                    print(f"Subscribed to audio track from {participant.identity}")
                    audio_stream = rtc.AudioStream(track)
                    
                    async def process_audio_stream():
                        vad_stream = vad.stream()
                        audio_buffer = []

                        async for frame_event in audio_stream:
                            frame = frame_event.frame
                            # Push frame into VAD
                            vad_stream.push_frame(frame)
                            
                            # Keep collecting the user's audio
                            audio_buffer.append(frame.data)
                            
                            # Check VAD events
                            async for event in vad_stream:
                                if event.type == silero.VADEventType.START_OF_SPEECH:
                                    print("User started speaking...")
                                    # We can optionally interrupt the AI track here
                                    pass
                                elif event.type == silero.VADEventType.END_OF_SPEECH:
                                    print("User stopped speaking. Triggering Chroma.")
                                    # Concatenate all PCM bytes collected during speech
                                    full_audio = b"".join(audio_buffer)
                                    # Send to processing queue
                                    speech_queue.put_nowait(full_audio)
                                    # Reset buffer for next utterance
                                    audio_buffer = []

                    # Run audio processing for this track in the background
                    asyncio.create_task(process_audio_stream())

            def run_inference_blocking(audio_bytes_raw):
                """
                OPTIMIZATION 3: Run the heavy generation in a blocking call mapped to a threadool.
                """
                start_t = time.time()
                
                # We need to wrap the raw PCM bytes into a small WAV payload for the processor
                # Or provide it directly if the processor accepts raw numpy arrays. 
                # FlashLabs Chroma processor expects a file path or a dictionary.
                # Here we write the chunk to a temporary file in memory.
                import tempfile
                import soundfile as sf
                
                # Convert the raw bytes (assuming 16kHz from LiveKit by default) to numpy array of floats
                audio_array = np.frombuffer(audio_bytes_raw, dtype=np.int16).astype(np.float32) / 32768.0
                
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_audio:
                    sf.write(tmp_audio.name, audio_array, 16000)
                    tmp_audio_path = tmp_audio.name
                
                # 1. Prepare conversation format
                conversation = [[
                    {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
                    {"role": "user", "content": [{"type": "audio", "audio": tmp_audio_path}]}
                ]]

                # 2. Process inputs
                inputs = self.processor(
                    conversation,
                    add_generation_prompt=True, 
                    tokenize=False,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # 3. Generate
                # OPTIMIZATION 4: Limit max tokens heavily and tune sampling parameters.
                output = self.model.generate(
                    **inputs, 
                    max_new_tokens=80, # Keep responses short -> less generation time -> lower latency
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.9,
                    use_cache=True # Critical for performance
                )

                # Cleanup temp file
                os.remove(tmp_audio_path)

                # 4. Decode audio tokens
                audio_values = self.model.codec_model.decode(output.permute(0, 2, 1)).audio_values
                # We want 1D numpy array
                audio_np = audio_values[0].squeeze().cpu().detach().numpy()
                
                print(f"Inference latency: {time.time() - start_t:.2f}s")
                return audio_np

            # Keep agent alive
            while True:
                await asyncio.sleep(1)

        # Start the worker
        # By setting `worker_type=livekit.agents.JobType.JT_ROOM`, we handle jobs as they come in
        opts = WorkerOptions(
            engine_args=[],
            entrypoint_fnc=entrypoint,
            prewarm_fnc=None
        )
        # We manually invoke the CLI runner loop within this Modal task
        # Modal keeps this method alive for up to 'timeout' seconds.
        # It's better for prod to run this headless using `asyncio.run`.
        print("Starting LiveKit Worker Loop inside Modal Container...")
        
        from livekit.agents.runner import run_app
        import sys
        # override argv to prevent CLI from parsing modal args
        sys.argv = ["agent.py", "start"] 
        await run_app(opts)

# Local entrypoint to trigger the app execution remotely on Modal.
@app.local_entrypoint()
def main():
    # Execute the worker remotely on Modal's hardware.
    # Provide the necessary API keys from `.env` to the Modal container.
    agent = ChromaVoiceAgent()
    
    # We pass these so the container has them. Or you can use modal secrets permanently.
    env_transfer = {
        "LIVEKIT_URL": os.environ.get("LIVEKIT_URL", "WSS_URL_HERE"),
        "LIVEKIT_API_KEY": os.environ.get("LIVEKIT_API_KEY", "API_KEY_HERE"),
        "LIVEKIT_API_SECRET": os.environ.get("LIVEKIT_API_SECRET", "API_SECRET_HERE"),
    }
    print("Deploying Chroma Agent to Modal...")
    agent.run_livekit_worker.remote(env_transfer)
