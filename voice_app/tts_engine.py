import base64
import io
import re
import time
import wave
import kala_tts
from huggingface_hub import hf_hub_download
from piper_tts import PiperVoice, SynthesisConfig


def clean_for_tts(text: str) -> str:
    """Strip markdown symbols and extra whitespace so local TTS speaks cleanly."""
    if not text:
        return ""
    text = re.sub(r"[*_`#~>]+", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class LocalTTSEngine:
    """100% Open-Source Local CPU Nepali TTS: Piper Chitwan, Piper Google (18 spk), and Kala v0.2."""

    def __init__(self, default_voice: str = "piper:chitwan"):
        t0 = time.perf_counter()
        self.default_voice = default_voice

        # Load Piper Chitwan Medium (local ONNX)
        ch_m = hf_hub_download("rhasspy/piper-voices", "ne/ne_NP/chitwan/medium/ne_NP-chitwan-medium.onnx", local_files_only=True)
        ch_c = hf_hub_download("rhasspy/piper-voices", "ne/ne_NP/chitwan/medium/ne_NP-chitwan-medium.onnx.json", local_files_only=True)
        self.piper_chitwan = PiperVoice.load(ch_m, config_path=ch_c)

        # Load Piper Google Medium (local ONNX, 18 speakers)
        go_m = hf_hub_download("rhasspy/piper-voices", "ne/ne_NP/google/medium/ne_NP-google-medium.onnx", local_files_only=True)
        go_c = hf_hub_download("rhasspy/piper-voices", "ne/ne_NP/google/medium/ne_NP-google-medium.onnx.json", local_files_only=True)
        self.piper_google = PiperVoice.load(go_m, config_path=go_c)

        # Warm up Kala-TTS v0.2 ONNX
        self.kala_speakers = list(kala_tts.list_speakers())
        _ = kala_tts.synthesize("नमस्ते", speaker="kala")

        # Warm up Piper Chitwan
        _buf = io.BytesIO()
        with wave.open(_buf, "wb") as wf:
            self.piper_chitwan.synthesize_wav("नमस्ते", wf)

        self.load_time_s = round(time.perf_counter() - t0, 2)

    def available_voices(self) -> list[dict]:
        voices = [
            {"id": "piper:chitwan", "label": "Piper Chitwan (Medium, local CPU)"},
            {"id": "piper:google:0", "label": "Piper Google #0 (local CPU)"},
            {"id": "piper:google:1", "label": "Piper Google #1 (local CPU)"},
            {"id": "piper:google:2", "label": "Piper Google #2 (local CPU)"},
            {"id": "piper:google:3", "label": "Piper Google #3 (local CPU)"},
            {"id": "piper:google:4", "label": "Piper Google #4 (local CPU)"},
            {"id": "piper:google:5", "label": "Piper Google #5 (local CPU)"},
            {"id": "kala:barsha", "label": "Kala — barsha (1.6h, ultra-fast)"},
            {"id": "kala:kala", "label": "Kala — kala (studio, ultra-fast)"},
            {"id": "kala:slr143_F", "label": "Kala — slr143_F (ultra-fast)"},
        ]
        return voices

    def synthesize(self, text: str, voice_id: str | None = None) -> dict:
        cleaned = clean_for_tts(text)
        if not cleaned:
            return {"wav_b64": "", "tts_ms": 0.0, "dur_s": 0.0, "rtf": 0.0, "text": "", "speaker": voice_id or self.default_voice}

        vid = voice_id or self.default_voice
        t0 = time.perf_counter()

        if vid.startswith("piper:chitwan"):
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                self.piper_chitwan.synthesize_wav(cleaned, wf)
            wav_bytes = buf.getvalue()
            sr = self.piper_chitwan.config.sample_rate
            dur_s = max(0.0, (len(wav_bytes) - 44) / (sr * 2))
        elif vid.startswith("piper:google"):
            parts = vid.split(":")
            spk_id = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 0
            spk_id = max(0, min(spk_id, self.piper_google.config.num_speakers - 1))
            syn_cfg = SynthesisConfig(speaker_id=spk_id)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                self.piper_google.synthesize_wav(cleaned, wf, syn_config=syn_cfg)
            wav_bytes = buf.getvalue()
            sr = self.piper_google.config.sample_rate
            dur_s = max(0.0, (len(wav_bytes) - 44) / (sr * 2))
        else:
            spk = vid.split(":", 1)[1] if vid.startswith("kala:") else "barsha"
            if spk not in self.kala_speakers:
                spk = "kala"
            wav_bytes = kala_tts.synthesize(cleaned, speaker=spk)
            dur_s = max(0.0, (len(wav_bytes) - 44) / (22050 * 2))

        tts_s = time.perf_counter() - t0
        rtf = tts_s / dur_s if dur_s > 0 else 0.0
        return {
            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "tts_ms": round(tts_s * 1000.0, 1),
            "dur_s": round(dur_s, 2),
            "rtf": round(rtf, 3),
            "speaker": vid,
            "text": cleaned,
        }
