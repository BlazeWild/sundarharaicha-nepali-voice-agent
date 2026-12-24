# Sundarharaicha Nepali Voice Agent (Local CPU STT + VAD + TTS)

Real-time Nepali–English voice assistant grounded in the **Sundarharaicha Municipality Citizen Charter 2081** (55 official municipal services).

- **VAD:** Silero VAD v5 ONNX + 80 Hz high-pass filter + RMS noise floor + barge-in
- **STT:** `gam30/nepali-automatic-speech-recognition` (`IndicConformer-CTC` ONNX, ~129M FP32 on CPU, ~12–20× faster than real time)
- **TTS (100% Local Open-Source CPU):** `Piper Chitwan (Medium)`, `Piper Google (Medium, 18 speakers)`, and `Kala v0.2 ONNX`
- **LLM (Live Switcher in Top-Left):**
  - `gemini-3.1-flash-lite` (Gemini API)
  - `gemma4:e2b` (Local GPU via Ollama, Q4_K_M, `think: false`)
- **UI:** ChatGPT-style interface with top voice orb, live in-bubble STT streaming, side mic button, collapsible audio/VAD settings, and greeting-before-listening flow.

---

## Phase 1 CPU STT Benchmark (AMD Ryzen 5 5600H, 7.4 GB RAM)

Tested on **13 real Nepali–English code-switched clips** (69.8 s total) from `nepglish-stt/nepglish-custom-stt-dataset`:

| Model | Params | Audio | RTF (CPU) | Speed vs RT | CER (dev) | WER (dev) |
|---|---|---|---|---|---|---|
| NepTrans v4 INT8 (`DontHash/neptrans-v4-ct2`) | ~1.55B | 16 kHz | 22.54× *(clip 1)* | 22.5× slower | 6.1% *(clip 1)* | 66.7% *(clip 1)* |
| **IndicConformer-CTC ONNX** (`gam30/...`) | ~129M | **16 kHz** | **0.083×** | **12.0× faster** | **14.54%** | 55.48% |
| **IndicConformer-CTC ONNX** (`gam30/...`) | ~129M | **8 kHz tel** | **0.134×** | **7.5× faster** | **14.99%** | 55.48% |
| Nepali Streaming Conformer (`ampixa/rani-asr`, RNNT/TDT) | 121.2M | 16 kHz | 0.142× | 7.0× faster | 20.47% | **52.90%** |
| Nepali Streaming Conformer (`ampixa/rani-asr`, RNNT/TDT) | 121.2M | 8 kHz tel | 0.123× | 8.1× faster | 20.33% | 56.77% |
| Nepali Streaming Conformer (`ampixa/rani-asr`, CTC) | 121.2M | 16 kHz | 0.127× | 7.9× faster | 26.71% | 57.42% |
| IndicWav2Vec + CTC (`sumanpaudel1997/...`) | 94.4M | 16 kHz | 0.196× | 5.1× faster | 19.58% | 63.87% |

See benchmark scripts and full JSON results in [`stt_bench/`](stt_bench/).

---

## Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment:**
   Copy `.env.example` to `.env` and set your `GEMINI_API_KEY` (and optional `HF_TOKEN`).
3. **Optional — local GPU LLM via Ollama:**
   ```bash
   ollama pull gemma4:e2b
   ```
4. **Run the server:**
   ```bash
   python -m uvicorn server:app --app-dir voice_app --host 127.0.0.1 --port 8000
   ```
5. Open **http://127.0.0.1:8000**, click the mic/orb, wait for the greeting, and speak.

*(Note: `voice_app/sundarharaicha_kb.py` loads `services_extracted.json` from `D:\Ashok\_AI\work\Sundarharaichavoiceagent\Municipility-Service-Voice-Agent\data\services_extracted.json` — update `SERVICES_JSON_PATH` if running on another machine.)*
