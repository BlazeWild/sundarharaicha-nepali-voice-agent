import math
import time
import librosa
import numpy as np
import onnxruntime as ort
import torch
import yaml
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly


class PureTorchNeMoMelPreprocessor:
    """Reproduces NeMo AudioToMelSpectrogramPreprocessor without nemo_toolkit."""

    def __init__(self, cfg: dict):
        self.sr = int(cfg.get("sample_rate", 16000))
        self.n_fft = int(cfg.get("n_fft", 512))
        self.win_length = int(round(cfg.get("window_size", 0.025) * self.sr))
        self.hop_length = int(round(cfg.get("window_stride", 0.01) * self.sr))
        self.n_mels = int(cfg.get("features", 80))
        self.preemph = float(cfg.get("preemph", 0.97)) if cfg.get("preemph") is not None else 0.0
        self.log = bool(cfg.get("log", True))
        self.log_zero_guard_value = float(cfg.get("log_zero_guard_value", 2 ** -24))
        self.normalize = str(cfg.get("normalize", "per_feature"))
        self.pad_to = int(cfg.get("pad_to", 0))
        self.pad_value = float(cfg.get("pad_value", 0.0))

        self.window = torch.hann_window(self.win_length, periodic=False)
        mel_fb = librosa.filters.mel(
            sr=self.sr,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            fmin=0.0,
            fmax=self.sr / 2.0,
            norm="slaney",
        )
        self.fb = torch.from_numpy(mel_fb).float()

    def __call__(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        x = torch.from_numpy(audio).float().unsqueeze(0)
        length = x.shape[1]

        if self.preemph > 0.0:
            x = torch.cat((x[:, :1], x[:, 1:] - self.preemph * x[:, :-1]), dim=1)

        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        spec = torch.view_as_real(stft)
        spec = spec.pow(2).sum(-1) + 1e-20  # power=2.0

        mel = torch.matmul(self.fb, spec)
        if self.log:
            mel = torch.log(mel + self.log_zero_guard_value)

        seq_len = int(math.floor(length / self.hop_length)) + 1
        seq_len = min(seq_len, mel.shape[-1])

        if self.normalize == "per_feature":
            valid = mel[:, :, :seq_len]
            mean = valid.mean(dim=-1, keepdim=True)
            std = valid.std(dim=-1, keepdim=True, unbiased=True) + 1e-5
            mel = (mel - mean) / std
            if seq_len < mel.shape[-1]:
                mel[:, :, seq_len:] = 0.0

        if self.pad_to > 0:
            pad_amt = (self.pad_to - (mel.shape[-1] % self.pad_to)) % self.pad_to
            if pad_amt > 0:
                mel = torch.nn.functional.pad(mel, (0, pad_amt), value=self.pad_value)

        return mel.numpy().astype(np.float32), seq_len


class IndicConformerONNX:
    """Fast CPU Nepali-English (Devanagari output) STT using IndicConformer-CTC ONNX."""

    REPO_ID = "gam30/nepali-automatic-speech-recognition"
    ONNX_FILE = "model_ctc.onnx"
    CFG_FILE = "model_config.yaml"

    def __init__(self, cpu_threads: int = 6):
        t0 = time.perf_counter()
        # Prevent PyTorch STFT from over-subscribing threads alongside ONNX Runtime
        torch.set_num_threads(1)
        onnx_path = hf_hub_download(
            repo_id=self.REPO_ID, filename=self.ONNX_FILE, local_files_only=True
        )
        cfg_path = hf_hub_download(
            repo_id=self.REPO_ID, filename=self.CFG_FILE, local_files_only=True
        )
        with open(cfg_path, "r", encoding="utf-8") as f:
            conf = yaml.safe_load(f)

        self.preprocessor = PureTorchNeMoMelPreprocessor(conf.get("preprocessor", {}))
        self.sample_rate = self.preprocessor.sr
        self.vocab = (
            conf.get("aux_ctc", {}).get("decoder", {}).get("vocabulary")
            or conf.get("decoder", {}).get("vocabulary")
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = cpu_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        ins = self.session.get_inputs()
        self.main_input = next((x for x in ins if "length" not in x.name.lower()), ins[0])
        self.length_input = next((x for x in ins if "length" in x.name.lower()), None)
        self.len_dtype = (
            np.int32 if (self.length_input and "int32" in self.length_input.type) else np.int64
        )
        self.load_time_s = round(time.perf_counter() - t0, 2)

        # Warmup once with 1s of silence so first live utterance is instant
        self.transcribe(np.zeros(self.sample_rate, dtype=np.float32))

    def _decode_ctc(self, logits: np.ndarray, encoded_len: int) -> str:
        greedy = logits[0].argmax(axis=-1)[:encoded_len]
        blank_id = logits.shape[-1] - 1
        collapsed = []
        prev = None
        for t in greedy:
            t = int(t)
            if t == prev or t == blank_id:
                prev = t
                continue
            collapsed.append(t)
            prev = t

        text = ""
        for i in collapsed:
            if 0 <= i < len(self.vocab):
                tok = self.vocab[i]
                if tok == "<unk>":
                    continue
                if tok.startswith("##"):
                    text += tok[2:]
                elif tok.startswith("▁"):
                    text += " " + tok[1:]
                else:
                    text += tok
        return text.replace("▁", " ").strip()

    def transcribe(self, audio_16k: np.ndarray, simulate_8k: bool = False) -> dict:
        if audio_16k.size < 1600:  # < 100 ms
            return {"text": "", "stt_ms": 0.0, "audio_s": 0.0, "rtf": 0.0}

        audio = np.clip(audio_16k.astype(np.float32), -1.0, 1.0)
        if simulate_8k:
            wav8 = resample_poly(audio, 1, 2)
            audio = np.clip(resample_poly(wav8, 2, 1), -1.0, 1.0).astype(np.float32)

        audio_s = float(len(audio)) / self.sample_rate
        t0 = time.perf_counter()

        mel, mel_len = self.preprocessor(audio)
        ort_inputs = {self.main_input.name: mel}
        if self.length_input is not None:
            ort_inputs[self.length_input.name] = np.array([mel_len], dtype=self.len_dtype)

        outputs = self.session.run(None, ort_inputs)
        logits = next((x for x in outputs if getattr(x, "ndim", 0) == 3), None)
        enc_len = next((x for x in outputs if getattr(x, "ndim", 0) == 1), None)
        enc_len_int = int(enc_len[0]) if enc_len is not None else logits.shape[1]
        text = self._decode_ctc(logits, enc_len_int)

        stt_s = time.perf_counter() - t0
        rtf = stt_s / audio_s if audio_s > 0 else 0.0
        return {
            "text": text,
            "stt_ms": round(stt_s * 1000.0, 1),
            "audio_s": round(audio_s, 2),
            "rtf": round(rtf, 3),
        }
