# Sundarharaicha Nepali Voice Agent

Real-time Nepali–English voice assistant grounded in the **Sundarharaicha Municipality Citizen Charter 2081** (55 official services).
**CPU handles all audio (VAD + STT + TTS); GPU runs only the local LLM.**

## Stack

| Component             | Model                                         | Runs On | Notes                                                   |
| --------------------- | --------------------------------------------- | ------- | ------------------------------------------------------- |
| **VAD**         | `Silero VAD v5 ONNX` + 80 Hz HPF            | CPU     | `<0.2 ms` / frame, noise gating & barge-in            |
| **STT**         | `IndicConformer-CTC ONNX` (`~129M`)       | CPU     | `0.048–0.083×` RTF (~12–21× faster than RT)       |
| **TTS**         | `Piper Google Medium #4` @ `1.3×`        | CPU     | `~0.135×` RTF, gapless Web Audio API playback        |
| **LLM (Local)** | `himalaya-gemma4:e2b` (`Q4_K_M`, 16K ctx) | GPU     | `~2.1 GB` VRAM, `40–50 tok/s`, `13/13` eval pass |
| **LLM (API)**   | `gemini-3.1-flash-lite`                     | Cloud   | Switchable live from the top-left dropdown              |

## Folder Structure

```text
├── voice_app/            # Real-time FastAPI + WebSocket voice agent & UI
│   ├── models/           # silero_vad.onnx
│   ├── static/           # ChatGPT-style voice UI (index.html)
│   ├── server.py         # WebSocket orchestrator (VAD -> STT -> LLM -> TTS)
│   ├── stt_engine.py     # IndicConformer-CTC ONNX wrapper
│   ├── tts_engine.py     # Piper Google #4 @ 1.3x wrapper
│   ├── vad_engine.py     # Silero VAD v5 + 80 Hz high-pass filter
│   └── sundarharaicha_kb.py
├── himalaya_eval/        # Qdrant RAG, tool-calling & hallucination eval suite
├── stt_bench/            # Phase 1 CPU STT benchmarks & JSON results
└── docs/                 # Hardware & LLM evaluation PDF reports
```

## Quick Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Add GEMINI_API_KEY (optional if using local Ollama only)

# 3. (Optional) Download & register local LLM in Ollama (requires Ollama >= 0.30.9)
mkdir -p himalaya_eval/models
hf download himalaya-ai/himalaya-gemma-4-e2b-it-gguf himalaya_gemma_4_q4_k_m.gguf --local-dir himalaya_eval/models
# Or download manually from:
# https://huggingface.co/himalaya-ai/himalaya-gemma-4-e2b-it-gguf
ollama create himalaya-gemma4:e2b -f himalaya_eval/Modelfile
ollama serve

# 4. Run the voice agent
python -m uvicorn server:app --app-dir voice_app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**, click the mic/orb, wait for the greeting to finish, and speak naturally in Nepali or Nepglish.

## Reports & Evaluations

- [`docs/Voice_Agent_Hardware_Guide_Nepal.pdf`](docs/Voice_Agent_Hardware_Guide_Nepal.pdf) — Compact production hardware options & live-verified Nepal prices.
- [`docs/Himalaya_vs_Native_Gemma4_E2B_Report.pdf`](docs/Himalaya_vs_Native_Gemma4_E2B_Report.pdf) — `himalaya-gemma4:e2b` (16K ctx) vs native `gemma4:e2b` (`13/13` Qdrant RAG, tool calling, hallucination, and instruction-following results).
