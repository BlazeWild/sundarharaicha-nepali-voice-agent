import json
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import signal
if not hasattr(signal, "SIGKILL"):
    signal.SIGKILL = signal.SIGTERM

import numpy as np
if not hasattr(np, "sctypes"):
    np.sctypes = {
        "int": [np.int8, np.int16, np.int32, np.int64],
        "uint": [np.uint8, np.uint16, np.uint32, np.uint64],
        "float": [np.float16, np.float32, np.float64],
        "complex": [np.complex64, np.complex128],
    }
import soundfile as sf
import torch
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf, open_dict
from scipy.signal import resample_poly
from metrics import corpus_metrics, wer, cer


NEMO_PATH = r"C:\Users\ashok\.cache\huggingface\hub\models--ampixa--rani-asr\snapshots\1e5647537a0c2de38472dca20033e59b3f6c81ef\nepali-conformer-streaming\nepali_conformer_streaming.nemo"


def run_benchmark(mode: str = "16k", decoder_type: str = "ctc", max_samples: int = 13):
    with open(os.path.join("stt_bench", "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)[:max_samples]

    torch.set_num_threads(6)
    t_load0 = time.perf_counter()
    print(f"Loading {NEMO_PATH} on CPU (decoder={decoder_type}) ...")
    model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(
        NEMO_PATH, map_location="cpu", strict=False
    )
    model.eval()
    with open_dict(model.cfg):
        model.cfg.validation_ds = OmegaConf.create({"use_start_end_token": False})
    if decoder_type == "ctc":
        model.change_decoding_strategy(decoder_type="ctc")
    else:
        model.change_decoding_strategy(model.cfg.decoding, decoder_type="rnnt")

    n_params = sum(p.numel() for p in model.parameters())
    load_time = time.perf_counter() - t_load0
    print(f"Loaded in {load_time:.2f}s | params={n_params/1e6:.1f}M | decoder={decoder_type}")

    wav_key = "wav_16k" if mode == "16k" else "wav_8k_tel"
    paths = [item[wav_key] for item in manifest]

    results = []
    refs, refs_dev, hyps = [], [], []
    total_audio = 0.0
    total_infer = 0.0

    with torch.inference_mode():
        for i, item in enumerate(manifest):
            wav_path = item[wav_key]
            dur = item["duration_s"]
            t0 = time.perf_counter()
            out = model.transcribe([wav_path], batch_size=1, verbose=False)
            if isinstance(out, tuple):
                out = out[0]
            hyp = out[0]
            text = hyp.text if hasattr(hyp, "text") else str(hyp)
            text = text.strip()
            dt = time.perf_counter() - t0
            rtf = dt / dur if dur > 0 else 0.0

            ref_dev = item.get("text_devanagari", item["text"])
            refs.append(item["text"])
            refs_dev.append(ref_dev)
            hyps.append(text)
            total_audio += dur
            total_infer += dt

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
        "model": f"ampixa/rani-asr nepali_conformer_streaming.nemo ({decoder_type}, FP32 CPU)",
        "params": f"~{n_params/1e6:.1f}M",
        "disk_mb": 485.6,
        "mode": mode,
        "decoder": decoder_type,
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
    out_path = os.path.join("stt_bench", f"results_rani_streaming_{decoder_type}_{mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== Nepali Streaming Conformer 121M ({decoder_type}, {mode}) SUMMARY ===")
    print(f"Samples: {len(manifest)} | Total audio: {total_audio:.1f}s | Infer: {total_infer:.1f}s | RTF: {overall_rtf:.3f}x")
    print(f"Corpus WER(mixed): {cm['wer_pct']:.2f}% | CER(mixed): {cm['cer_pct']:.2f}%")
    print(f"Corpus WER(dev)  : {cm_dev['wer_pct']:.2f}% | CER(dev)  : {cm_dev['cer_pct']:.2f}%")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "16k"
    dec = sys.argv[2] if len(sys.argv) > 2 else "ctc"
    max_s = int(sys.argv[3]) if len(sys.argv) > 3 else 13
    run_benchmark(mode=mode, decoder_type=dec, max_samples=max_s)
