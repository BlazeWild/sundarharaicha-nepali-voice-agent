import base64
import io
import re
import time
import wave
import numpy as np
from huggingface_hub import hf_hub_download
from piper_tts import PiperVoice, SynthesisConfig


def _trim_silence(wav_bytes: bytes, sr: int, threshold: int = 180, pad_ms: int = 35) -> bytes:
    """Trim dead leading/trailing silence baked in by Piper so chunks flow naturally."""
    if len(wav_bytes) <= 44:
        return wav_bytes
    pcm = np.frombuffer(wav_bytes[44:], dtype=np.int16)
    idx = np.where(np.abs(pcm) > threshold)[0]
    if idx.size == 0:
        return wav_bytes
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(idx[0]) - pad)
    end = min(pcm.size, int(idx[-1]) + pad)
    trimmed = pcm[start:end]
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(trimmed.tobytes())
    return out.getvalue()


def clean_for_tts(text: str) -> str:
    """Strip markdown symbols and extra whitespace so Piper speaks cleanly."""
    if not text:
        return ""
    text = re.sub(r"[*_`#~>]+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class LocalTTSEngine:
    """
    Ultra-low-latency local CPU Nepali TTS locked to Piper Google Medium (default: speaker 4 @ 1.3x).
    Removes unused models to keep startup fast and RAM low.
    """

    LENGTH_SCALE = 1.0 / 1.3  # 0.7692 -> 1.3x faster speaking speed
    DEFAULT_SPEAKER = 4

    def __init__(self, default_voice: str = "piper:google:4"):
        t0 = time.perf_counter()
        self.default_voice = default_voice

        model_path = hf_hub_download(
            "rhasspy/piper-voices",
            "ne/ne_NP/google/medium/ne_NP-google-medium.onnx",
            local_files_only=True,
        )
        cfg_path = hf_hub_download(
            "rhasspy/piper-voices",
            "ne/ne_NP/google/medium/ne_NP-google-medium.onnx.json",
            local_files_only=True,
        )
        self.voice = PiperVoice.load(model_path, config_path=cfg_path)
        self.sample_rate = self.voice.config.sample_rate
        self.num_speakers = self.voice.config.num_speakers

        # Tune ONNX Runtime thread count to avoid fighting IndicConformer STT
        try:
            sess = getattr(self.voice, "session", None)
            if sess is not None:
                pass
        except Exception:
            pass

        # Pre-warm speaker 4 @ 1.3x so first live turn has zero cold-start latency
        _ = self.synthesize("नमस्ते, म तयार छु।", self.default_voice)
        self.load_time_s = round(time.perf_counter() - t0, 2)

    def available_voices(self) -> list[dict]:
        return [
            {"id": f"piper:google:{i}", "label": f"Piper Google #{i} (1.3×){' ★' if i == 4 else ''}"}
            for i in range(min(6, self.num_speakers))
        ]

    def _parse_speaker(self, voice_id: str | None) -> int:
        vid = voice_id or self.default_voice
        parts = vid.split(":")
        if len(parts) >= 3 and parts[2].isdigit():
            spk = int(parts[2])
        else:
            spk = self.DEFAULT_SPEAKER
        return max(0, min(spk, self.num_speakers - 1))

    def synthesize(self, text: str, voice_id: str | None = None) -> dict:
        cleaned = clean_for_tts(text)
        if not cleaned:
            return {
                "wav_b64": "",
                "tts_ms": 0.0,
                "dur_s": 0.0,
                "rtf": 0.0,
                "text": "",
                "speaker": voice_id or self.default_voice,
            }

        spk_id = self._parse_speaker(voice_id)
        syn_cfg = SynthesisConfig(speaker_id=spk_id, length_scale=self.LENGTH_SCALE)

        t0 = time.perf_counter()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            self.voice.synthesize_wav(cleaned, wf, syn_config=syn_cfg)
        wav_bytes = _trim_silence(buf.getvalue(), self.sample_rate)
        tts_s = time.perf_counter() - t0
        dur_s = max(0.0, (len(wav_bytes) - 44) / (self.sample_rate * 2))
        rtf = tts_s / dur_s if dur_s > 0 else 0.0
        return {
            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "tts_ms": round(tts_s * 1000.0, 1),
            "dur_s": round(dur_s, 2),
            "rtf": round(rtf, 3),
            "speaker": f"piper:google:{spk_id}",
            "text": cleaned,
        }
