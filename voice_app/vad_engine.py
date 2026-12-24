from pathlib import Path
import numpy as np
import onnxruntime as ort


class HighPassFilter:
    """Lightweight 1-pole high-pass filter (~80 Hz @ 16 kHz) to kill AC hum, fan rumble, and DC offset."""

    def __init__(self, cutoff_hz: float = 80.0, sr: int = 16000):
        rc = 1.0 / (2.0 * np.pi * cutoff_hz)
        dt = 1.0 / sr
        self.alpha = float(rc / (rc + dt))
        self.prev_x = 0.0
        self.prev_y = 0.0

    def reset(self):
        self.prev_x = 0.0
        self.prev_y = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        y = np.empty_like(x, dtype=np.float32)
        alpha = self.alpha
        px = self.prev_x
        py = self.prev_y
        for i in range(x.size):
            xi = float(x[i])
            yi = alpha * (py + xi - px)
            y[i] = yi
            px = xi
            py = yi
        self.prev_x = px
        self.prev_y = py
        return y


class SileroVAD:
    """Streaming Silero VAD v5 on CPU via ONNX Runtime (<0.2 ms per 32 ms frame @ 16 kHz)."""

    FRAME_SAMPLES = 512   # 32 ms @ 16 kHz
    CONTEXT_SAMPLES = 64  # required by Silero VAD v5

    def __init__(self, model_path: str | None = None, sr: int = 16000):
        if model_path is None:
            model_path = str(Path(__file__).resolve().parent / "models" / "silero_vad.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.sr = int(sr)
        self._sr_arr = np.array(self.sr, dtype=np.int64)
        self.reset()

    def reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        self._pending = np.zeros(0, dtype=np.float32)

    def _infer_frame(self, frame_512: np.ndarray) -> float:
        inp = np.concatenate([self._context, frame_512.reshape(1, self.FRAME_SAMPLES)], axis=1)
        out, state_n = self.session.run(
            None,
            {"input": inp.astype(np.float32), "state": self._state, "sr": self._sr_arr},
        )
        self._state = state_n
        self._context = inp[:, -self.CONTEXT_SAMPLES :]
        return float(out[0, 0])

    def process_chunk(self, audio_16k: np.ndarray) -> list[tuple[np.ndarray, float, float]]:
        """Feeds arbitrary-length 16 kHz float32 audio and returns (frame_512, speech_prob, rms) tuples."""
        if audio_16k.size == 0:
            return []
        self._pending = np.concatenate([self._pending, audio_16k.astype(np.float32)])
        results = []
        while self._pending.size >= self.FRAME_SAMPLES:
            frame = self._pending[: self.FRAME_SAMPLES]
            self._pending = self._pending[self.FRAME_SAMPLES :]
            rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
            prob = self._infer_frame(frame)
            results.append((frame, prob, rms))
        return results
