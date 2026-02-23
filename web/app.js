const connectButton = document.getElementById("connect-button");
const clearChatButton = document.getElementById("clear-chat-button");
const voiceSelect = document.getElementById("voice-select");
const systemPromptInput = document.getElementById("system-prompt");
const temperatureInput = document.getElementById("temperature");
const topPInput = document.getElementById("top-p");
const maxTokensInput = document.getElementById("max-tokens");

const temperatureValue = document.getElementById("temperature-value");
const topPValue = document.getElementById("top-p-value");
const maxTokensValue = document.getElementById("max-tokens-value");

const stateLabel = document.getElementById("state-label");
const latencyLabel = document.getElementById("latency-label");
const durationLabel = document.getElementById("duration-label");
const speechCaption = document.getElementById("speech-caption");
const sessionPill = document.getElementById("session-pill");
const orb = document.getElementById("orb");
const conversation = document.getElementById("conversation");

const VAD_THRESHOLD = 0.02;
const VAD_SILENCE_MS = 650;
const VAD_MIN_UTTERANCE_MS = 420;
const MIN_BLOB_BYTES = 1800;

const state = {
  connected: false,
  sessionId: null,
  stream: null,
  audioContext: null,
  analyser: null,
  analyserBuffer: null,
  rafId: null,
  recorder: null,
  chunks: [],
  utteranceStartedAt: 0,
  lastVoiceAt: 0,
  recordingUtterance: false,
  pendingInference: false,
  assistantAudio: null,
  assistantSpeaking: false,
  recognition: null,
  recognitionDone: null,
  interimText: "",
  finalText: "",
};

function supportsSpeechRecognition() {
  return "webkitSpeechRecognition" in window || "SpeechRecognition" in window;
}

function speechRecognitionCtor() {
  return window.SpeechRecognition || window.webkitSpeechRecognition;
}

function setOrbState(nextState) {
  orb.className = `orb state-${nextState}`;
}

function setUiState(label) {
  stateLabel.textContent = label;
}

function nowTime() {
  const dt = new Date();
  return `${dt.getHours().toString().padStart(2, "0")}:${dt.getMinutes().toString().padStart(2, "0")}:${dt
    .getSeconds()
    .toString()
    .padStart(2, "0")}`;
}

function formatMs(ms) {
  if (!Number.isFinite(ms)) return "-";
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(2)}s`;
}

function updateStateView() {
  if (!state.connected) {
    setOrbState("idle");
    setUiState("Idle");
    connectButton.textContent = "Start Voice Session";
    sessionPill.textContent = "Session: not connected";
    return;
  }

  connectButton.textContent = "Stop Session";
  sessionPill.textContent = `Session: ${state.sessionId}`;

  if (state.pendingInference) {
    setOrbState("thinking");
    setUiState("Thinking");
    return;
  }
  if (state.assistantSpeaking) {
    setOrbState("assistant-speaking");
    setUiState("Assistant Speaking");
    return;
  }
  if (state.recordingUtterance) {
    setOrbState("user-speaking");
    setUiState("User Speaking");
    return;
  }
  setOrbState("listening");
  setUiState("Listening");
}

function addMessage({ role, text, audioDataUri, extraMeta = "" }) {
  const row = document.createElement("article");
  row.className = `msg ${role === "assistant" ? "msg-assistant" : "msg-user"}`;

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.textContent = `${role === "assistant" ? "Assistant" : "You"} - ${nowTime()}${extraMeta ? ` - ${extraMeta}` : ""}`;

  row.appendChild(meta);

  if (text) {
    const content = document.createElement("p");
    content.className = "msg-content";
    content.textContent = text;
    row.appendChild(content);
  }

  if (audioDataUri) {
    const player = document.createElement("audio");
    player.controls = true;
    player.src = audioDataUri;
    row.appendChild(player);
  }

  conversation.appendChild(row);
  conversation.scrollTop = conversation.scrollHeight;
}

function clearConversation() {
  conversation.innerHTML = "";
}

function pickSupportedMimeType() {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
  for (const type of candidates) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(type)) {
      return type;
    }
  }
  return "";
}

function extensionFromMimeType(mimeType) {
  if (mimeType.includes("webm")) return "webm";
  if (mimeType.includes("mp4") || mimeType.includes("aac")) return "m4a";
  if (mimeType.includes("wav")) return "wav";
  return "webm";
}

function updateSliderLabels() {
  temperatureValue.textContent = Number(temperatureInput.value).toFixed(2);
  topPValue.textContent = Number(topPInput.value).toFixed(2);
  maxTokensValue.textContent = `${Number(maxTokensInput.value)}`;
}

async function fetchConfig() {
  const res = await fetch("/api/config");
  if (!res.ok) {
    throw new Error("Unable to load server config.");
  }
  const data = await res.json();

  voiceSelect.innerHTML = "";
  for (const voice of data.voices) {
    const option = document.createElement("option");
    option.value = voice;
    option.textContent = voice.replaceAll("_", " ");
    voiceSelect.appendChild(option);
  }
  voiceSelect.value = data.default_voice;
  systemPromptInput.value = data.default_system_prompt;
}

async function ensureSession() {
  if (state.sessionId) return;
  const res = await fetch("/api/session", { method: "POST" });
  if (!res.ok) {
    throw new Error("Unable to start a session.");
  }
  const data = await res.json();
  state.sessionId = data.session_id;
}

function stopAssistantPlayback() {
  if (state.assistantAudio) {
    state.assistantAudio.pause();
    state.assistantAudio.currentTime = 0;
    state.assistantAudio = null;
    state.assistantSpeaking = false;
    updateStateView();
  }
}

function startRecognitionTurn() {
  if (!supportsSpeechRecognition()) {
    state.recognition = null;
    state.recognitionDone = Promise.resolve("");
    return;
  }

  const Ctor = speechRecognitionCtor();
  const rec = new Ctor();
  rec.lang = "en-US";
  rec.continuous = false;
  rec.interimResults = true;
  rec.maxAlternatives = 1;
  state.interimText = "";
  state.finalText = "";

  state.recognitionDone = new Promise((resolve) => {
    rec.onresult = (event) => {
      let interim = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        const phrase = event.results[i][0]?.transcript || "";
        if (event.results[i].isFinal) {
          state.finalText = `${state.finalText} ${phrase}`.trim();
        } else {
          interim = `${interim} ${phrase}`.trim();
        }
      }
      state.interimText = interim;
      const preview = `${state.finalText} ${state.interimText}`.trim();
      speechCaption.textContent = preview || "Listening...";
    };

    rec.onerror = () => {};
    rec.onend = () => {
      const transcript = `${state.finalText} ${state.interimText}`.trim();
      state.recognition = null;
      resolve(transcript);
    };
  });

  state.recognition = rec;
  try {
    rec.start();
  } catch (_) {
    state.recognition = null;
    state.recognitionDone = Promise.resolve("");
  }
}

function stopRecognitionTurn() {
  if (state.recognition) {
    try {
      state.recognition.stop();
    } catch (_) {}
  }
  return state.recognitionDone || Promise.resolve("");
}

function createRecorder() {
  const mimeType = pickSupportedMimeType();
  const options = mimeType ? { mimeType } : undefined;
  return new MediaRecorder(state.stream, options);
}

function startUtterance() {
  if (!state.connected || state.pendingInference || state.recordingUtterance) return;

  stopAssistantPlayback();
  startRecognitionTurn();
  state.chunks = [];
  state.recorder = createRecorder();
  state.recordingUtterance = true;
  state.utteranceStartedAt = performance.now();
  state.lastVoiceAt = performance.now();

  state.recorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) {
      state.chunks.push(event.data);
    }
  };

  state.recorder.onstop = async () => {
    const transcript = await stopRecognitionTurn();
    const mimeType = state.recorder?.mimeType || "audio/webm";
    const blob = new Blob(state.chunks, { type: mimeType });
    state.chunks = [];
    state.recorder = null;
    state.recordingUtterance = false;
    updateStateView();

    if (!state.connected) {
      return;
    }

    if (blob.size < MIN_BLOB_BYTES) {
      speechCaption.textContent = transcript || "Ignored short utterance";
      return;
    }

    speechCaption.textContent = transcript || "Voice captured";
    await sendTurn(blob, transcript);
  };

  // Use a single finalized blob on stop for better container integrity.
  state.recorder.start();
  updateStateView();
}

function stopUtterance() {
  if (!state.recordingUtterance || !state.recorder) return;
  if (state.recorder.state !== "inactive") {
    state.recorder.stop();
  }
}

function computeRms() {
  if (!state.analyser || !state.analyserBuffer) return 0;
  state.analyser.getFloatTimeDomainData(state.analyserBuffer);
  let sumSquares = 0;
  for (let i = 0; i < state.analyserBuffer.length; i += 1) {
    const x = state.analyserBuffer[i];
    sumSquares += x * x;
  }
  return Math.sqrt(sumSquares / state.analyserBuffer.length);
}

function vadLoop() {
  if (!state.connected) return;

  const now = performance.now();
  const rms = computeRms();

  if (rms > VAD_THRESHOLD) {
    if (!state.recordingUtterance && !state.pendingInference) {
      startUtterance();
    }
    state.lastVoiceAt = now;
  }

  if (state.recordingUtterance) {
    const elapsed = now - state.utteranceStartedAt;
    const silence = now - state.lastVoiceAt;
    if (elapsed > VAD_MIN_UTTERANCE_MS && silence > VAD_SILENCE_MS) {
      stopUtterance();
    }
  }

  state.rafId = requestAnimationFrame(vadLoop);
}

async function playAssistantAudio(dataUri, durationMs) {
  state.assistantAudio = new Audio(dataUri);
  state.assistantSpeaking = true;
  updateStateView();

  await new Promise((resolve) => {
    state.assistantAudio.onended = () => resolve();
    state.assistantAudio.onerror = () => resolve();
    state.assistantAudio.play().catch(() => resolve());
  });

  state.assistantAudio = null;
  state.assistantSpeaking = false;
  durationLabel.textContent = formatMs(durationMs);
  updateStateView();
}

async function sendTurn(audioBlob, userTranscript) {
  if (!state.sessionId) {
    await ensureSession();
  }

  const userText = userTranscript || "[voice input]";
  addMessage({ role: "user", text: userText });

  state.pendingInference = true;
  updateStateView();

  const formData = new FormData();
  const ext = extensionFromMimeType(audioBlob.type || "");
  const filename = `turn-${Date.now()}.${ext}`;
  formData.append("session_id", state.sessionId);
  formData.append("audio", audioBlob, filename);
  formData.append("voice_name", voiceSelect.value);
  formData.append("system_prompt", systemPromptInput.value.trim());
  formData.append("temperature", temperatureInput.value);
  formData.append("top_p", topPInput.value);
  formData.append("max_new_tokens", maxTokensInput.value);
  if (userTranscript) {
    formData.append("user_transcript", userTranscript);
  }

  try {
    const res = await fetch("/api/respond", { method: "POST", body: formData });
    if (!res.ok) {
      const body = await res.text();
      let errorMessage = body || "Request failed";
      try {
        const parsed = JSON.parse(body);
        if (parsed?.detail) errorMessage = parsed.detail;
      } catch (_) {}
      throw new Error(errorMessage);
    }
    const payload = await res.json();
    const dataUri = `data:${payload.audio_mime_type};base64,${payload.audio_base64}`;
    latencyLabel.textContent = formatMs(payload.latency_ms);

    addMessage({
      role: "assistant",
      text: "Voice response",
      audioDataUri: dataUri,
      extraMeta: `latency ${formatMs(payload.latency_ms)}`,
    });

    state.pendingInference = false;
    updateStateView();
    await playAssistantAudio(dataUri, payload.assistant_audio_duration_ms);
  } catch (error) {
    state.pendingInference = false;
    updateStateView();
    addMessage({
      role: "assistant",
      text: `Error: ${error.message}`,
    });
  }
}

async function startSession() {
  if (state.connected) return;
  await ensureSession();

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
      channelCount: 1,
    },
  });

  const audioContext = new window.AudioContext();
  const source = audioContext.createMediaStreamSource(stream);
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 2048;
  source.connect(analyser);

  state.stream = stream;
  state.audioContext = audioContext;
  state.analyser = analyser;
  state.analyserBuffer = new Float32Array(analyser.fftSize);
  state.connected = true;
  speechCaption.textContent = supportsSpeechRecognition()
    ? "Listening for voice..."
    : "Listening for voice... (browser speech captions unavailable)";

  updateStateView();
  vadLoop();
}

function stopSession() {
  if (!state.connected) return;

  stopUtterance();
  stopRecognitionTurn();
  stopAssistantPlayback();
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
  }
  if (state.audioContext) {
    state.audioContext.close().catch(() => {});
  }

  state.connected = false;
  state.stream = null;
  state.audioContext = null;
  state.analyser = null;
  state.analyserBuffer = null;
  state.recorder = null;
  state.recordingUtterance = false;
  state.pendingInference = false;
  state.assistantSpeaking = false;
  speechCaption.textContent = "Session stopped.";
  updateStateView();
}

connectButton.addEventListener("click", async () => {
  connectButton.disabled = true;
  try {
    if (state.connected) {
      stopSession();
    } else {
      await startSession();
    }
  } catch (error) {
    addMessage({ role: "assistant", text: `Error: ${error.message}` });
    stopSession();
  } finally {
    connectButton.disabled = false;
  }
});

clearChatButton.addEventListener("click", () => {
  clearConversation();
});

temperatureInput.addEventListener("input", updateSliderLabels);
topPInput.addEventListener("input", updateSliderLabels);
maxTokensInput.addEventListener("input", updateSliderLabels);

async function bootstrap() {
  updateSliderLabels();
  updateStateView();
  try {
    await fetchConfig();
  } catch (error) {
    addMessage({ role: "assistant", text: `Configuration error: ${error.message}` });
  }
}

bootstrap();
