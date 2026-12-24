import json
import os
import sys
import time
import tracemalloc
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
from metrics import corpus_metrics, wer, cer


def run_benchmark(mode: str = "16k", language: str | None = None, beam_size: int = 1, max_samples: int = 10):
    with open(os.path.join("stt_bench", "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)[:max_samples]

    model_dir = r"C:\Users\ashok\.cache\huggingface\hub\models--DontHash--neptrans-v4-ct2\snapshots\7af30bbdf306e2b21096aec078d536f87c0f7eba"
    if not os.path.isdir(model_dir):
        model_dir = snapshot_download(
            repo_id="DontHash/neptrans-v4-ct2",
            revision="v4.0.0",
            allow_patterns=["model.bin", "config.json", "tokenizer.json", "vocabulary.json", "vocab.json", "preprocessor_config.json", "special_tokens_map.json", "added_tokens.json", "normalizer.json"],
            local_files_only=True,
        )
    print(f"Loading NepTrans v4 INT8 on CPU from {model_dir} ...")
    t_load0 = time.perf_counter()
    model = WhisperModel(
        model_dir,
        device="cpu",
        compute_type="int8",
        cpu_threads=6,
    )
    load_time = time.perf_counter() - t_load0
    print(f"Loaded in {load_time:.2f}s (device=cpu, compute_type=int8, threads=6)")

    # Warmup on first clip (short pass) to avoid counting one-time overhead
    wav_key = "wav_16k" if mode == "16k" else "wav_8k_tel"

    results = []
    refs, hyps = [], []
    total_audio = 0.0
    total_infer = 0.0

    for i, item in enumerate(manifest):
        wav_path = item[wav_key]
        dur = item["duration_s"]
        t0 = time.perf_counter()
        segments, info = model.transcribe(
            wav_path,
            language=language,
            task="transcribe",
            beam_size=beam_size,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        dt = time.perf_counter() - t0
        rtf = dt / dur if dur > 0 else 0.0

        refs.append(item["text"])
        hyps.append(text)
        total_audio += dur
        total_infer += dt

        sw = wer(item["text"], text) * 100
        sc = cer(item["text"], text) * 100
        print(f"[{i+1:02d}/{len(manifest)}] dur={dur:.2f}s infer={dt:.2f}s RTF={rtf:.2f}x lang={info.language} WER={sw:.1f}% CER={sc:.1f}%")
        print(f"  REF: {item['text']}")
        print(f"  HYP: {text}")
        results.append({
            "id": item["id"],
            "bucket": item["bucket"],
            "duration_s": dur,
            "infer_s": round(dt, 4),
            "rtf": round(rtf, 4),
            "detected_lang": info.language,
            "ref": item["text"],
            "hyp": text,
            "wer_pct": round(sw, 2),
            "cer_pct": round(sc, 2),
        })

    cm = corpus_metrics(refs, hyps)
    overall_rtf = total_infer / total_audio if total_audio > 0 else 0.0
    summary = {
        "model": "DontHash/neptrans-v4-ct2 (INT8 CPU)",
        "params": "~1.55B (Whisper Large v3 + LoRA merged)",
        "disk_mb": 1551.3,
        "mode": mode,
        "language_arg": language,
        "beam_size": beam_size,
        "num_samples": len(manifest),
        "load_time_s": round(load_time, 2),
        "total_audio_s": round(total_audio, 2),
        "total_infer_s": round(total_infer, 2),
        "avg_rtf": round(overall_rtf, 3),
        "wer_pct": round(cm["wer_pct"], 2),
        "cer_pct": round(cm["cer_pct"], 2),
        "results": results,
    }
    out_path = os.path.join("stt_bench", f"results_neptrans_{mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== NepTrans v4 INT8 ({mode}) SUMMARY ===")
    print(f"Samples: {len(manifest)} | Total audio: {total_audio:.1f}s | Infer: {total_infer:.1f}s | RTF: {overall_rtf:.3f}x")
    print(f"Corpus WER: {cm['wer_pct']:.2f}% | Corpus CER: {cm['cer_pct']:.2f}%")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "16k"
    max_s = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    lang = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "auto" else None
    run_benchmark(mode=mode, language=lang, beam_size=1, max_samples=max_s)
