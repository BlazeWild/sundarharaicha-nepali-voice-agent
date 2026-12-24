import json
import math
import os
import sys
import time
import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import yaml
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly
from metrics import corpus_metrics, wer, cer


class PureTorchNeMoMelPreprocessor:
    """Reproduces NeMo AudioToMelSpectrogramPreprocessor without installing nemo_toolkit."""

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
        self.dither = 0.0  # disabled for eval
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
        self.fb = torch.from_numpy(mel_fb).float()  # (n_mels, n_fft//2 + 1)

    def __call__(self, audio: np.ndarray) -> tuple[np.ndarray, int]:
        x = torch.from_numpy(audio).float().unsqueeze(0)  # (1, T)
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
        spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-20)
        spec = spec.pow(2.0)  # power spectrogram (mag_power=2.0)

        mel = torch.matmul(self.fb, spec)  # (1, n_mels, frames)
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


def decode_ctc(logits: np.ndarray, encoded_len: int, vocab: list[str]) -> str:
    greedy = logits[0].argmax(axis=-1)[:encoded_len]
    blank_id = logits.shape[-1] - 1
    collapsed, prev = [], None
    for t in greedy:
        t = int(t)
        if t == prev or t == blank_id:
            prev = t
            continue
        collapsed.append(t)
        prev = t
    text = ""
    for i in collapsed:
        if 0 <= i < len(vocab):
            tok = vocab[i]
            if tok.startswith("##"):
                text += tok[2:]
            elif tok.startswith("▁"):
                text += " " + tok[1:]
            else:
                text += tok
    return text.strip().replace("▁", " ")


def run_benchmark(mode: str = "16k", max_samples: int = 20, onnx_file: str = "model_ctc.onnx"):
    with open(os.path.join("stt_bench", "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)[:max_samples]

    onnx_path = hf_hub_download(
        repo_id="gam30/nepali-automatic-speech-recognition",
        filename=onnx_file,
        local_files_only=True,
    )
    cfg_path = hf_hub_download(
        repo_id="gam30/nepali-automatic-speech-recognition",
        filename="model_config.yaml",
        local_files_only=True,
    )

    t_load0 = time.perf_counter()
    with open(cfg_path, "r", encoding="utf-8") as f:
        conf = yaml.safe_load(f)
    prep_cfg = conf.get("preprocessor", {})
    preprocessor = PureTorchNeMoMelPreprocessor(prep_cfg)
    vocab = (
        conf.get("aux_ctc", {}).get("decoder", {}).get("vocabulary")
        or conf.get("decoder", {}).get("vocabulary")
    )
    print(f"Preprocessor: sr={preprocessor.sr}, n_mels={preprocessor.n_mels}, n_fft={preprocessor.n_fft}, "
          f"win={preprocessor.win_length}, hop={preprocessor.hop_length}, preemph={preprocessor.preemph}, "
          f"norm={preprocessor.normalize}, vocab={len(vocab)}")

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 6
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
    load_time = time.perf_counter() - t_load0

    ins = session.get_inputs()
    print(f"ONNX loaded in {load_time:.2f}s | inputs={[ (x.name, x.shape, x.type) for x in ins ]}")
    main_input = next((x for x in ins if "length" not in x.name.lower()), ins[0])
    length_input = next((x for x in ins if "length" in x.name.lower()), None)
    len_dtype = np.int32 if (length_input and "int32" in length_input.type) else np.int64

    wav_key = "wav_16k" if mode == "16k" else "wav_8k_tel"
    results = []
    refs, refs_dev, hyps = [], [], []
    total_audio = 0.0
    total_infer = 0.0

    for i, item in enumerate(manifest):
        wav_path = item[wav_key]
        dur = item["duration_s"]
        audio, sr = sf.read(wav_path)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != preprocessor.sr:
            audio = resample_poly(audio, preprocessor.sr, sr)
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

        t0 = time.perf_counter()
        if len(main_input.shape) == 2:
            ort_inputs = {main_input.name: audio[None, :]}
            if length_input is not None:
                ort_inputs[length_input.name] = np.array([audio.shape[0]], dtype=len_dtype)
        else:
            mel, mel_len = preprocessor(audio)
            ort_inputs = {main_input.name: mel}
            if length_input is not None:
                ort_inputs[length_input.name] = np.array([mel_len], dtype=len_dtype)

        outputs = session.run(None, ort_inputs)
        logits = next((x for x in outputs if getattr(x, "ndim", 0) == 3), None)
        enc_len = next((x for x in outputs if getattr(x, "ndim", 0) == 1), None)
        enc_len_int = int(enc_len[0]) if enc_len is not None else logits.shape[1]
        text = decode_ctc(logits, enc_len_int, vocab)
        dt = time.perf_counter() - t0
        rtf = dt / dur if dur > 0 else 0.0

        refs.append(item["text"])
        refs_dev.append(item.get("text_devanagari", item["text"]))
        hyps.append(text)
        total_audio += dur
        total_infer += dt

        ref_dev = item.get("text_devanagari", item["text"])
        sw = wer(ref_dev, text) * 100
        sc = cer(ref_dev, text) * 100
        print(f"[{i+1:02d}/{len(manifest)}] dur={dur:.2f}s infer={dt:.3f}s RTF={rtf:.3f}x WER(dev)={sw:.1f}% CER(dev)={sc:.1f}%")
        print(f"  REF(mix): {item['text']}")
        print(f"  REF(dev): {ref_dev}")
        print(f"  HYP     : {text}")
        results.append({
            "id": item["id"],
            "bucket": item["bucket"],
            "duration_s": dur,
            "infer_s": round(dt, 4),
            "rtf": round(rtf, 4),
            "ref": item["text"],
            "ref_dev": ref_dev,
            "hyp": text,
            "wer_dev_pct": round(sw, 2),
            "cer_dev_pct": round(sc, 2),
        })

    cm = corpus_metrics(refs, hyps)
    cm_dev = corpus_metrics(refs_dev, hyps)
    overall_rtf = total_infer / total_audio if total_audio > 0 else 0.0
    summary = {
        "model": f"gam30/nepali-automatic-speech-recognition ({onnx_file}, CPU)",
        "params": "~129M",
        "disk_mb": 493.1 if "quant" not in onnx_file else 140.5,
        "mode": mode,
        "num_samples": len(manifest),
        "load_time_s": round(load_time, 2),
        "total_audio_s": round(total_audio, 2),
        "total_infer_s": round(total_infer, 2),
        "avg_rtf": round(overall_rtf, 3),
        "wer_pct": round(cm["wer_pct"], 2),
        "cer_pct": round(cm["cer_pct"], 2),
        "wer_dev_pct": round(cm_dev["wer_pct"], 2),
        "cer_dev_pct": round(cm_dev["cer_pct"], 2),
        "results": results,
    }
    out_path = os.path.join("stt_bench", f"results_conformer_onnx_{mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== IndicConformer-CTC ONNX INT8 ({mode}) SUMMARY ===")
    print(f"Samples: {len(manifest)} | Total audio: {total_audio:.1f}s | Infer: {total_infer:.1f}s | RTF: {overall_rtf:.3f}x")
    print(f"Corpus WER(mixed): {cm['wer_pct']:.2f}% | CER(mixed): {cm['cer_pct']:.2f}%")
    print(f"Corpus WER(dev)  : {cm_dev['wer_pct']:.2f}% | CER(dev)  : {cm_dev['cer_pct']:.2f}%")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "16k"
    max_s = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    onnx_file = sys.argv[3] if len(sys.argv) > 3 else "model_ctc.onnx"
    run_benchmark(mode=mode, max_samples=max_s, onnx_file=onnx_file)
