import io
import json
import os
import re
import numpy as np
import pandas as pd
import soundfile as sf
from huggingface_hub import hf_hub_download
from scipy.signal import resample_poly


def classify_script(text: str) -> str:
    dev = len(re.findall(r"[\u0900-\u097F]", text))
    lat = len(re.findall(r"[A-Za-z]", text))
    if dev > 0 and lat > 0:
        return "mixed"
    if dev > 0:
        return "nepali"
    if lat > 0:
        return "english"
    return "other"


def main():
    out_dir = os.path.join("stt_bench", "test_audio")
    os.makedirs(out_dir, exist_ok=True)
    out_dir_8k = os.path.join("stt_bench", "test_audio_8k")
    os.makedirs(out_dir_8k, exist_ok=True)

    parquet_path = hf_hub_download(
        repo_id="nepglish-stt/nepglish-custom-stt-dataset",
        repo_type="dataset",
        filename="data/test-00000-of-00001.parquet",
        local_files_only=True,
    )
    df = pd.read_parquet(parquet_path)
    print(f"Loaded test parquet: {len(df)} rows, columns={list(df.columns)}")
    print("Sample text rows:")
    for i in range(min(5, len(df))):
        print(f"  [{i}] {df.iloc[i].get('text', '')[:100]!r}")

    # Classify script buckets
    df["bucket"] = df["text"].astype(str).apply(classify_script)
    print("\nBucket counts:", df["bucket"].value_counts().to_dict())

    # Pick 20 diverse samples (or up to 20 evenly spaced) with audio duration 2s-15s
    selected = []
    seen_speakers = set()
    for idx in range(len(df)):
        row = df.iloc[idx]
        text = str(row["text"]).strip()
        if not text:
            continue
        aud = row["audio"]
        if isinstance(aud, dict):
            raw = aud.get("bytes")
            path = aud.get("path")
            if raw is not None:
                wav, sr = sf.read(io.BytesIO(raw))
            elif path and os.path.exists(path):
                wav, sr = sf.read(path)
            else:
                continue
        else:
            continue
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        dur = len(wav) / sr
        if dur < 1.5 or dur > 18.0:
            continue
        spk = str(row.get("speaker_id", idx))
        if len(selected) < 12 or spk not in seen_speakers:
            if sr != 16000:
                wav16 = resample_poly(wav, 16000, sr).astype(np.float32)
            else:
                wav16 = wav.astype(np.float32)
            wav16 = np.clip(wav16, -1.0, 1.0)
            sid = f"sample_{len(selected):02d}"
            p16 = os.path.join(out_dir, f"{sid}.wav")
            sf.write(p16, wav16, 16000)

            # Simulate 8 kHz telephone audio (downsample to 8 kHz, then upsample back to 16 kHz)
            wav8 = resample_poly(wav16, 1, 2)
            wav8_up16 = np.clip(resample_poly(wav8, 2, 1), -1.0, 1.0).astype(np.float32)
            p8 = os.path.join(out_dir_8k, f"{sid}.wav")
            sf.write(p8, wav8_up16, 16000)

            selected.append({
                "id": sid,
                "wav_16k": os.path.abspath(p16),
                "wav_8k_tel": os.path.abspath(p8),
                "duration_s": round(len(wav16) / 16000.0, 3),
                "speaker_id": spk,
                "bucket": row["bucket"],
                "text": text,
                "text_devanagari": str(row.get("text_devanagari", text)).strip(),
            })
            seen_speakers.add(spk)
        if len(selected) >= 20:
            break

    manifest_path = os.path.join("stt_bench", "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)
    total_dur = sum(x["duration_s"] for x in selected)
    print(f"\nSaved {len(selected)} test clips ({total_dur:.1f}s total) to {manifest_path}")
    bucket_counts = {}
    for x in selected:
        bucket_counts[x["bucket"]] = bucket_counts.get(x["bucket"], 0) + 1
    print("Selected buckets:", bucket_counts)


if __name__ == "__main__":
    main()
