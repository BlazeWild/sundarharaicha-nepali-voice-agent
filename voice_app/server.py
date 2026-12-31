import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

from stt_engine import IndicConformerONNX
from sundarharaicha_kb import GREETING_TEXT, SYSTEM_PROMPT, SundarharaichaKB
from tts_engine import LocalTTSEngine
from vad_engine import HighPassFilter, SileroVAD

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "himalaya-gemma4:e2b").strip()

stt_model: IndicConformerONNX | None = None
tts_model: LocalTTSEngine | None = None
kb: SundarharaichaKB | None = None
genai_client: genai.Client | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global stt_model, tts_model, kb, genai_client
    kb = SundarharaichaKB()
    print(f"Sundarharaicha KB loaded ({len(kb.services)} services)")
    print("Loading IndicConformer-CTC ONNX on CPU ...")
    stt_model = IndicConformerONNX(cpu_threads=6)
    print(f"STT ready in {stt_model.load_time_s}s (sample_rate={stt_model.sample_rate})")
    print("Loading Optimized Local CPU TTS (Piper Google #4 @ 1.3x) ...")
    tts_model = LocalTTSEngine(default_voice="piper:google:4")
    print(f"TTS ready in {tts_model.load_time_s}s ({len(tts_model.available_voices())} local voices)")
    _v = SileroVAD()
    print("Silero VAD v5 ONNX ready")
    del _v
    if GEMINI_API_KEY:
        genai_client = genai.Client(api_key=GEMINI_API_KEY)
        print(f"Gemini client ready (model={GEMINI_MODEL})")
    else:
        print("WARNING: GEMINI_API_KEY not found in .env — STT-only mode active.")
    yield


app = FastAPI(title="Nepali Real-Time STT + Silero VAD + Gemini + TTS", lifespan=lifespan)
static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(static_dir / "index.html"))


@app.get("/api/health")
async def health():
    return JSONResponse({
        "status": "ok",
        "stt_model": "IndicConformer-CTC ONNX (gam30, ~129M FP32 CPU)",
        "stt_loaded": stt_model is not None,
        "stt_load_time_s": stt_model.load_time_s if stt_model else None,
        "vad_model": "Silero VAD v5 ONNX (CPU)",
        "tts_voices": tts_model.available_voices() if tts_model else [],
        "kb_services": len(kb.services) if kb else 0,
        "greeting": GREETING_TEXT,
        "llm_model": GEMINI_MODEL,
        "ollama_model": OLLAMA_MODEL,
        "llm_ready": genai_client is not None,
    })


SENTENCE_END_CHARS = ("।", "?", "!", "\n")
CLAUSE_END_CHARS = (",", ";", ":")
ABBREV_SUFFIXES = ("रु.", "नं.", "आ.व.", "व.", "प्रा.लि.", "लि.", "ई.", "वि.सं.", "डा.", "श्री.")


def _is_real_period(s: str, idx: int) -> bool:
    """Return True if s[idx] == '.' is a real sentence end (not रु., नं., आ.व., decimal like 1.5, etc.)."""
    if idx + 1 < len(s) and s[idx + 1].isdigit():
        return False
    # Wait for the next character if '.' is at the very end of the streaming buffer
    before = s[: idx + 1].rstrip()
    for abbr in ABBREV_SUFFIXES:
        if before.endswith(abbr):
            return False
    return True


def _pop_tts_chunk(buf: str, is_first: bool = False) -> tuple[str | None, int, str]:
    """
    Split ONLY at natural linguistic boundaries (never mid-phrase at arbitrary char counts!),
    so Piper produces natural intonation and never pauses in the middle of a phrase:
      1. Real sentence end (। ? ! newline, or non-abbreviation '.'): 160 ms pause
      2. Natural clause end (, ; :) once phrase is substantial (>=28 chars): 60 ms pause
    """
    s = buf
    # 1. Strong sentence boundary
    for i, ch in enumerate(s):
        if ch in SENTENCE_END_CHARS:
            chunk = s[: i + 1].strip()
            if len(chunk) >= 2:
                return chunk, 160, s[i + 1 :]
        elif ch == "." and _is_real_period(s, i):
            # Need at least 1 char after '.' to be sure it isn't part of an abbreviation or decimal
            if i + 1 < len(s) and s[i + 1] in (" ", "\n", "\t"):
                chunk = s[: i + 1].strip()
                if len(chunk) >= 4:
                    return chunk, 160, s[i + 1 :]

    # 2. Natural clause boundary (comma / semicolon / colon) — only on a real phrase
    min_clause = 22 if is_first else 32
    for i, ch in enumerate(s):
        if ch in CLAUSE_END_CHARS and i + 1 >= min_clause:
            chunk = s[: i + 1].strip()
            return chunk, 60, s[i + 1 :]

    return None, 0, s


async def stream_llm_reply(
    ws: WebSocket,
    history: list[types.Content],
    user_text: str,
    llm_provider: str = "ollama",
    tts_enabled: bool = True,
    tts_voice: str = "piper:google:4",
):
    use_ollama = llm_provider == "ollama"
    if not use_ollama and not genai_client:
        await ws.send_json({"type": "error", "message": "GEMINI_API_KEY is missing in .env. Switch to Gemma 4 E2B (Local) in top-left."})
        return

    # Ground this turn strictly in the retrieved Sundarharaicha Citizen Charter 2081 context
    # Use top_k=2 for Ollama (faster prefill / lower TTFT on 4GB GPU) and top_k=3 for Gemini API
    turn_context = kb.format_context(user_text, top_k=2 if use_ollama else 3) if kb else ""
    turn_system_prompt = f"{SYSTEM_PROMPT}\n\n{turn_context}" if turn_context else SYSTEM_PROMPT

    history.append(types.Content(role="user", parts=[types.Part(text=user_text)]))
    await ws.send_json({"type": "llm_start", "provider": llm_provider, "model": OLLAMA_MODEL if use_ollama else GEMINI_MODEL})

    t0 = time.perf_counter()
    ttft_ms = None
    first_tts_ms = None
    full_reply = []
    sent_buf = ""
    tts_seq = 0

    tts_q: asyncio.Queue = asyncio.Queue()

    async def _tts_consumer():
        nonlocal tts_seq, first_tts_ms
        while True:
            item = await tts_q.get()
            if item is None:
                break
            text_to_speak, pause_ms = item
            if not (tts_enabled and tts_model and text_to_speak.strip()):
                continue
            tts_res = await asyncio.to_thread(tts_model.synthesize, text_to_speak, tts_voice)
            if tts_res["wav_b64"]:
                tts_seq += 1
                if first_tts_ms is None:
                    first_tts_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                await ws.send_json({
                    "type": "tts_audio",
                    "seq": tts_seq,
                    "text": tts_res["text"],
                    "wav_b64": tts_res["wav_b64"],
                    "pause_ms": pause_ms,
                    "tts_ms": tts_res["tts_ms"],
                    "dur_s": tts_res["dur_s"],
                    "rtf": tts_res["rtf"],
                    "speaker": tts_res["speaker"],
                    "first_tts_ms": first_tts_ms,
                })

    tts_task = asyncio.create_task(_tts_consumer())

    try:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        if use_ollama:
            ollama_msgs = [{"role": "system", "content": turn_system_prompt}]
            for c in history:
                role = "assistant" if c.role == "model" else "user"
                txt = "".join((p.text or "") for p in (c.parts or []))
                if txt:
                    ollama_msgs.append({"role": role, "content": txt})

            def _worker():
                try:
                    payload = {
                        "model": OLLAMA_MODEL,
                        "messages": ollama_msgs,
                        "stream": True,
                        "think": False,
                        "keep_alive": "30m",
                        "options": {"num_ctx": 2048, "temperature": 0.4, "num_predict": 160},
                    }
                    with httpx.Client(timeout=120.0) as client:
                        with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as resp:
                            if resp.status_code != 200:
                                body = resp.read().decode("utf-8", errors="ignore")[:240]
                                loop.call_soon_threadsafe(queue.put_nowait, ("err", f"Ollama HTTP {resp.status_code}: {body}"))
                                return
                            # Strip any inline thought blocks (<think>...</think> or <|channel>thought...<channel|>)
                            in_think = False
                            pending = ""
                            for line in resp.iter_lines():
                                if not line:
                                    continue
                                data = json.loads(line)
                                if data.get("error"):
                                    loop.call_soon_threadsafe(queue.put_nowait, ("err", str(data["error"])))
                                    return
                                txt = data.get("message", {}).get("content", "")
                                if txt:
                                    pending += txt
                                    while pending:
                                        if in_think:
                                            end_tags = ("</think>", "<channel|>")
                                            found = [(pending.find(t), t) for t in end_tags if t in pending]
                                            if found:
                                                pos, tag = min(found, key=lambda x: x[0])
                                                pending = pending[pos + len(tag) :]
                                                in_think = False
                                            else:
                                                break
                                        else:
                                            start_tags = ("<think>", "<|channel>thought")
                                            found = [(pending.find(t), t) for t in start_tags if t in pending]
                                            if found:
                                                pos, tag = min(found, key=lambda x: x[0])
                                                emit = pending[:pos]
                                                if emit:
                                                    loop.call_soon_threadsafe(queue.put_nowait, ("chunk", emit))
                                                pending = pending[pos + len(tag) :]
                                                in_think = True
                                            elif "<" in pending and len(pending) - pending.rfind("<") < 20:
                                                # Hold potential partial opening tag
                                                cut = pending.rfind("<")
                                                emit = pending[:cut]
                                                if emit:
                                                    loop.call_soon_threadsafe(queue.put_nowait, ("chunk", emit))
                                                pending = pending[cut:]
                                                break
                                            else:
                                                loop.call_soon_threadsafe(queue.put_nowait, ("chunk", pending))
                                                pending = ""
                                if data.get("done"):
                                    if pending and not in_think:
                                        loop.call_soon_threadsafe(queue.put_nowait, ("chunk", pending))
                                    break
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("err", f"Ollama error: {exc}"))
        else:
            def _worker():
                try:
                    cfg = types.GenerateContentConfig(
                        system_instruction=turn_system_prompt,
                        temperature=0.3,
                        max_output_tokens=512,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    )
                    for chunk in genai_client.models.generate_content_stream(
                        model=GEMINI_MODEL,
                        contents=history,
                        config=cfg,
                    ):
                        txt = getattr(chunk, "text", None)
                        if txt:
                            loop.call_soon_threadsafe(queue.put_nowait, ("chunk", txt))
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("err", str(exc)))

        worker_task = asyncio.create_task(asyncio.to_thread(_worker))

        queued_any_tts = False
        while True:
            kind, payload = await queue.get()
            if kind == "chunk":
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                full_reply.append(payload)
                sent_buf += payload
                await ws.send_json({
                    "type": "llm_chunk",
                    "text": payload,
                    "ttft_ms": ttft_ms,
                })
                # Non-blocking: enqueue speakable phrase immediately with punctuation-aware pause_ms
                while True:
                    chunk_txt, pause_ms, sent_buf = _pop_tts_chunk(sent_buf, is_first=not queued_any_tts)
                    if not chunk_txt:
                        break
                    queued_any_tts = True
                    await tts_q.put((chunk_txt, pause_ms))
            elif kind == "err":
                await ws.send_json({"type": "error", "message": payload})
                break
            else:
                break

        await worker_task
        reply_text = "".join(full_reply).strip()
        if sent_buf.strip():
            await tts_q.put((sent_buf.strip(), 160))
        await tts_q.put(None)
        await tts_task

        if reply_text:
            history.append(types.Content(role="model", parts=[types.Part(text=reply_text)]))
            if len(history) > 40:
                del history[:-40]

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        await ws.send_json({
            "type": "llm_done",
            "text": reply_text,
            "ttft_ms": ttft_ms,
            "first_tts_ms": first_tts_ms,
            "total_ms": total_ms,
        })
    except Exception as exc:
        await ws.send_json({"type": "error", "message": str(exc)})


@app.websocket("/ws/voice")
async def ws_voice(ws: WebSocket):
    await ws.accept()
    history: list[types.Content] = []
    sr = 16000

    vad = SileroVAD(sr=sr)
    hpf = HighPassFilter(cutoff_hz=80.0, sr=sr)

    cfg = {
        "llm_provider": "ollama",
        "telephone_8k": False,
        "auto_send": True,
        "tts_enabled": True,
        "tts_voice": "piper:google:4",
        "silence_ms": 700,
        "vad_threshold": 0.58,
        "noise_floor_rms": 0.008,
        "min_speech_ms": 320,
        "highpass_on": True,
    }

    # VAD & chunked long-speech state (supports seamless 15-60s continuous speech!)
    pre_roll_frames: list[np.ndarray] = []
    max_pre_frames = 10            # 320ms pre-roll
    confirm_frames: list[np.ndarray] = []
    min_confirm_frames = 3         # 96ms confirmation (faster speech start)
    speech_frames: list[np.ndarray] = []
    committed_texts: list[str] = []
    committed_audio_s = 0.0
    committed_stt_ms = 0.0
    voiced_frame_count = 0
    silence_ms_accum = 0.0
    is_speaking = False
    last_partial_ts = 0.0
    last_vad_emit_ts = 0.0
    partial_task: asyncio.Task | None = None
    last_partial_text = ""
    cancel_llm = False

    await ws.send_json({
        "type": "ready",
        "stt_model": "IndicConformer-CTC ONNX",
        "vad_model": "Silero VAD v5 ONNX",
        "tts_voices": tts_model.available_voices() if tts_model else [],
        "kb_services": len(kb.services) if kb else 0,
        "greeting": GREETING_TEXT,
        "llm_model": GEMINI_MODEL,
        "ollama_model": OLLAMA_MODEL,
        "llm_ready": genai_client is not None,
    })

    # Seed conversation history with the official Sundarharaicha greeting
    # (Frontend will speak it when the user clicks Talk, BEFORE starting the mic.)
    history.append(types.Content(role="model", parts=[types.Part(text=GREETING_TEXT)]))

    def _reset_utterance():
        nonlocal confirm_frames, speech_frames, committed_texts, committed_audio_s, committed_stt_ms
        nonlocal voiced_frame_count, silence_ms_accum, is_speaking, last_partial_text
        confirm_frames = []
        speech_frames = []
        committed_texts = []
        committed_audio_s = 0.0
        committed_stt_ms = 0.0
        voiced_frame_count = 0
        silence_ms_accum = 0.0
        is_speaking = False
        last_partial_text = ""

    async def _run_partial_bg(snap: np.ndarray, prefix: str, tel: bool):
        nonlocal last_partial_text
        try:
            res = await asyncio.to_thread(stt_model.transcribe, snap, tel)
            full = (prefix + " " + res["text"]).strip() if prefix else res["text"].strip()
            if is_speaking and full and full != last_partial_text:
                last_partial_text = full
                await ws.send_json({
                    "type": "partial",
                    "text": full,
                    "stt_ms": res["stt_ms"],
                    "audio_s": round(committed_audio_s + res["audio_s"], 2),
                    "rtf": res["rtf"],
                })
        except Exception:
            pass

    async def _commit_phrase_chunk():
        """Commit an 8-14s phrase chunk so IndicConformer always stays in its fast, accurate window."""
        nonlocal speech_frames, committed_audio_s, committed_stt_ms
        if not speech_frames:
            return
        audio_chunk = np.concatenate(speech_frames)
        # Keep 160ms overlap in the next chunk only? No, split cleanly at micro-pause/boundary
        speech_frames = []
        res = await asyncio.to_thread(stt_model.transcribe, audio_chunk, bool(cfg["telephone_8k"]))
        if res["text"].strip():
            committed_texts.append(res["text"].strip())
        committed_audio_s += res["audio_s"]
        committed_stt_ms += res["stt_ms"]
        prefix = " ".join(committed_texts).strip()
        if prefix:
            await ws.send_json({
                "type": "partial",
                "text": prefix,
                "stt_ms": res["stt_ms"],
                "audio_s": round(committed_audio_s, 2),
                "rtf": res["rtf"],
            })

    async def finalize_utterance(force: bool = False):
        nonlocal partial_task
        if partial_task and not partial_task.done():
            partial_task.cancel()
        partial_task = None

        if not speech_frames and not committed_texts:
            _reset_utterance()
            await ws.send_json({"type": "partial", "text": "", "clear": True})
            return

        voiced_ms = voiced_frame_count * 32.0
        tel = bool(cfg["telephone_8k"])

        # Transcribe remaining tail frames
        tail_res = {"text": "", "stt_ms": 0.0, "audio_s": 0.0, "rtf": 0.0}
        if speech_frames:
            tail_audio = np.concatenate(speech_frames)
            tail_res = await asyncio.to_thread(stt_model.transcribe, tail_audio, tel)

        full_parts = list(committed_texts)
        if tail_res["text"].strip():
            full_parts.append(tail_res["text"].strip())
        text = " ".join(full_parts).strip()
        total_audio_s = round(committed_audio_s + tail_res["audio_s"], 2)
        total_stt_ms = round(committed_stt_ms + tail_res["stt_ms"], 1)
        total_rtf = round((total_stt_ms / 1000.0) / total_audio_s, 3) if total_audio_s > 0 else 0.0
        _reset_utterance()

        if (not force and voiced_ms < float(cfg["min_speech_ms"]) and not text) or not text:
            await ws.send_json({"type": "partial", "text": "", "clear": True, "rejected": True})
            return

        await ws.send_json({
            "type": "final_transcript",
            "text": text,
            "stt_ms": total_stt_ms,
            "audio_s": total_audio_s,
            "rtf": total_rtf,
            "voiced_ms": round(voiced_ms),
        })

        if cfg["auto_send"]:
            await stream_llm_reply(
                ws, history, text,
                llm_provider=str(cfg["llm_provider"]),
                tts_enabled=bool(cfg["tts_enabled"]),
                tts_voice=str(cfg["tts_voice"]),
            )

    try:
        while True:
            msg = await ws.receive()

            if "bytes" in msg and msg["bytes"] is not None:
                raw = msg["bytes"]
                if len(raw) < 2:
                    continue
                chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if cfg["highpass_on"]:
                    chunk = hpf.process(chunk)

                frames = vad.process_chunk(chunk)
                now = time.perf_counter()
                max_prob = 0.0
                max_rms = 0.0

                start_thr = float(cfg["vad_threshold"])
                end_thr = max(0.20, start_thr - 0.18)
                noise_floor = float(cfg["noise_floor_rms"])

                for frame, prob, rms in frames:
                    if prob > max_prob:
                        max_prob = prob
                    if rms > max_rms:
                        max_rms = rms

                    frame_voiced_start = (prob >= start_thr) and (rms >= noise_floor)
                    frame_voiced_cont = (prob >= end_thr) and (rms >= noise_floor * 0.7)

                    if not is_speaking:
                        if frame_voiced_start:
                            confirm_frames.append(frame)
                            if len(confirm_frames) >= min_confirm_frames:
                                is_speaking = True
                                speech_frames = list(pre_roll_frames) + list(confirm_frames)
                                voiced_frame_count = len(confirm_frames)
                                confirm_frames = []
                                silence_ms_accum = 0.0
                                await ws.send_json({"type": "barge_in"})
                        else:
                            if confirm_frames:
                                pre_roll_frames.extend(confirm_frames)
                                confirm_frames = []
                            pre_roll_frames.append(frame)
                            if len(pre_roll_frames) > max_pre_frames:
                                pre_roll_frames = pre_roll_frames[-max_pre_frames:]
                    else:
                        speech_frames.append(frame)
                        chunk_ms = len(speech_frames) * 32.0
                        if frame_voiced_cont:
                            voiced_frame_count += 1
                            silence_ms_accum = 0.0
                        else:
                            silence_ms_accum += 32.0

                        # Smart chunking for long 15-60s continuous speech:
                        # 1) After 8s, split cleanly on any brief >=190ms breath/micro-pause
                        # 2) Hard split at 13s so ONNX stays super fast & never drops words
                        if (chunk_ms >= 8000.0 and silence_ms_accum >= 190.0) or chunk_ms >= 13000.0:
                            if partial_task and not partial_task.done():
                                partial_task.cancel()
                            await _commit_phrase_chunk()
                            silence_ms_accum = 0.0
                            continue

                        # End of full turn on silence timeout (or 60s total safety cap)
                        if silence_ms_accum >= float(cfg["silence_ms"]) or (committed_audio_s + chunk_ms / 1000.0) >= 60.0:
                            await finalize_utterance()
                            break

                # Emit live Silero VAD probability meter (~every 90ms)
                if frames and (now - last_vad_emit_ts) * 1000.0 >= 90.0:
                    last_vad_emit_ts = now
                    await ws.send_json({
                        "type": "vad",
                        "prob": round(max_prob, 3),
                        "rms": round(max_rms, 4),
                        "speaking": is_speaking,
                    })

                # NON-BLOCKING partial transcription while speaking (snappy & never stalls WebSocket!)
                cur_chunk_s = (len(speech_frames) * 32.0) / 1000.0
                adaptive_interval_ms = max(220.0, cur_chunk_s * 40.0)
                if (
                    is_speaking
                    and (partial_task is None or partial_task.done())
                    and len(speech_frames) >= 10
                    and (now - last_partial_ts) * 1000.0 >= adaptive_interval_ms
                ):
                    last_partial_ts = now
                    snap = np.concatenate(speech_frames)
                    prefix = " ".join(committed_texts).strip()
                    partial_task = asyncio.create_task(
                        _run_partial_bg(snap, prefix, bool(cfg["telephone_8k"]))
                    )

            elif "text" in msg and msg["text"] is not None:
                data = json.loads(msg["text"])
                mtype = data.get("type")

                if mtype == "config":
                    for k in ("llm_provider", "telephone_8k", "auto_send", "tts_enabled", "tts_voice", "silence_ms", "vad_threshold", "noise_floor_rms", "min_speech_ms", "highpass_on"):
                        if k in data:
                            cfg[k] = data[k]
                elif mtype == "commit":
                    await finalize_utterance(force=True)
                elif mtype == "play_greeting":
                    if cfg["tts_enabled"] and tts_model:
                        tts_res = await asyncio.to_thread(
                            tts_model.synthesize, GREETING_TEXT, str(cfg["tts_voice"])
                        )
                        await ws.send_json({
                            "type": "greeting_audio",
                            "text": GREETING_TEXT,
                            "wav_b64": tts_res["wav_b64"],
                            "tts_ms": tts_res["tts_ms"],
                            "dur_s": tts_res["dur_s"],
                            "rtf": tts_res["rtf"],
                            "speaker": tts_res["speaker"],
                        })
                    else:
                        await ws.send_json({
                            "type": "greeting_audio",
                            "text": GREETING_TEXT,
                            "wav_b64": "",
                        })
                elif mtype == "cancel":
                    # Immediately abort in-flight STT/partials and discard buffered audio
                    if partial_task and not partial_task.done():
                        partial_task.cancel()
                    partial_task = None
                    vad.reset()
                    hpf.reset()
                    pre_roll_frames = []
                    _reset_utterance()
                    await ws.send_json({"type": "partial", "text": "", "clear": True})
                    await ws.send_json({"type": "stopped"})
                elif mtype == "clear":
                    if partial_task and not partial_task.done():
                        partial_task.cancel()
                    history.clear()
                    vad.reset()
                    hpf.reset()
                    pre_roll_frames = []
                    _reset_utterance()
                    history.append(types.Content(role="model", parts=[types.Part(text=GREETING_TEXT)]))
                    await ws.send_json({"type": "cleared", "greeting": GREETING_TEXT})
                elif mtype == "text_message":
                    text = str(data.get("text", "")).strip()
                    if text:
                        await ws.send_json({
                            "type": "final_transcript",
                            "text": text,
                            "stt_ms": 0.0,
                            "audio_s": 0.0,
                            "rtf": 0.0,
                        })
                        if cfg["auto_send"]:
                            await stream_llm_reply(
                                ws, history, text,
                                llm_provider=str(cfg["llm_provider"]),
                                tts_enabled=bool(cfg["tts_enabled"]),
                                tts_voice=str(cfg["tts_voice"]),
                            )

    except WebSocketDisconnect:
        if partial_task and not partial_task.done():
            partial_task.cancel()
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
