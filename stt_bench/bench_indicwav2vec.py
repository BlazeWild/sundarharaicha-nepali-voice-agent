import json
import os
import sys
import time
import numpy as np
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from scipy.signal import resample_poly
from metrics import corpus_metrics, wer, cer


def build_wav2vec2_from_hf_safetensors(model_dir: str):
    """Loads HF Wav2Vec2ForCTC safetensors into torchaudio without needing transformers>=2.6 torch."""
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(model_dir, "vocab.json"), "r", encoding="utf-8") as f:
        vocab = json.load(f)
    id2tok = {v: k for k, v in vocab.items()}

    # Build matching torchaudio wav2vec2_model
    extractor_conv_layer_config = [
        (c, k, s) for c, k, s in zip(cfg["conv_dim"], cfg["conv_kernel"], cfg["conv_stride"])
    ]
    model = torchaudio.models.wav2vec2_model(
        extractor_mode="group_norm" if cfg.get("feat_extract_norm") == "group" else "layer_norm",
        extractor_conv_layer_config=extractor_conv_layer_config,
        extractor_conv_bias=cfg.get("conv_bias", False),
        encoder_embed_dim=cfg["hidden_size"],
        encoder_projection_dropout=cfg.get("feat_proj_dropout", 0.0),
        encoder_pos_conv_kernel=cfg.get("num_conv_pos_embeddings", 128),
        encoder_pos_conv_groups=cfg.get("num_conv_pos_embedding_groups", 16),
        encoder_num_layers=cfg["num_hidden_layers"],
        encoder_num_heads=cfg["num_attention_heads"],
        encoder_attention_dropout=cfg.get("attention_dropout", 0.0),
        encoder_ff_interm_features=cfg["intermediate_size"],
        encoder_ff_interm_dropout=cfg.get("activation_dropout", 0.0),
        encoder_dropout=cfg.get("hidden_dropout", 0.0),
        encoder_layer_norm_first=cfg.get("do_stable_layer_norm", False),
        encoder_layer_drop=0.0,
        aux_num_out=cfg["vocab_size"],
    )

    sd = load_file(os.path.join(model_dir, "model.safetensors"))
    converted = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("wav2vec2."):
            nk = nk[len("wav2vec2."):]
        # Feature extractor
        if nk.startswith("feature_extractor.conv_layers."):
            nk = nk.replace("feature_extractor.conv_layers.", "feature_extractor.conv_layers.")
            nk = nk.replace(".conv.weight", ".conv.weight")
            nk = nk.replace(".layer_norm.", ".layer_norm.")
        # Feature projection
        nk = nk.replace("feature_projection.layer_norm.", "encoder.feature_projection.layer_norm.")
        nk = nk.replace("feature_projection.projection.", "encoder.feature_projection.projection.")
        # Pos conv embed (handle both weight_g/v and parametrizations.weight.original0/1)
        if "encoder.pos_conv_embed.conv." in nk:
            nk = nk.replace("encoder.pos_conv_embed.conv.parametrizations.weight.original0", "encoder.transformer.pos_conv_embed.conv.weight_g")
            nk = nk.replace("encoder.pos_conv_embed.conv.parametrizations.weight.original1", "encoder.transformer.pos_conv_embed.conv.weight_v")
            nk = nk.replace("encoder.pos_conv_embed.conv.", "encoder.transformer.pos_conv_embed.conv.")
        # Encoder layer norm
        if nk.startswith("encoder.layer_norm."):
            nk = nk.replace("encoder.layer_norm.", "encoder.transformer.layer_norm.")
        # Encoder layers
        if nk.startswith("encoder.layers."):
            nk = nk.replace("encoder.layers.", "encoder.transformer.layers.")
            nk = nk.replace(".attention.q_proj.", ".attention.q_proj.")
            nk = nk.replace(".attention.k_proj.", ".attention.k_proj.")
            nk = nk.replace(".attention.v_proj.", ".attention.v_proj.")
            nk = nk.replace(".attention.out_proj.", ".attention.out_proj.")
            nk = nk.replace(".layer_norm.", ".layer_norm.")
            nk = nk.replace(".feed_forward.intermediate_dense.", ".feed_forward.intermediate_dense.")
            nk = nk.replace(".feed_forward.output_dense.", ".feed_forward.output_dense.")
            nk = nk.replace(".final_layer_norm.", ".final_layer_norm.")
        # LM head
        if nk.startswith("lm_head."):
            nk = nk.replace("lm_head.", "aux.")
        converted[nk] = v

    missing, unexpected = model.load_state_dict(converted, strict=False)
    print(f"IndicWav2Vec loaded | missing={len(missing)} unexpected={len(unexpected)}")
    if missing:
        print("  sample missing:", missing[:5])
    if unexpected:
        print("  sample unexpected:", unexpected[:5])
    model.eval()
    return model, id2tok, cfg.get("pad_token_id", 80), cfg.get("word_delimiter_token", "|")


def ctc_greedy_decode(logits: torch.Tensor, id2tok: dict, blank_id: int, word_delim: str) -> str:
    ids = logits[0].argmax(dim=-1).tolist()
    out = []
    prev = None
    for idx in ids:
        if idx == prev or idx == blank_id:
            prev = idx
            continue
        prev = idx
        tok = id2tok.get(idx, "")
        if tok in ("[PAD]", "[UNK]", "<s>", "</s>"):
            continue
        out.append(" " if tok == word_delim else tok)
    return "".join(out).strip()


def run_benchmark(mode: str = "16k", max_samples: int = 20):
    with open(os.path.join("stt_bench", "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)[:max_samples]

    model_dir = snapshot_download(
        repo_id="sumanpaudel1997/nepali-asr-indicwav2vec",
        local_files_only=True,
    )
    t_load0 = time.perf_counter()
    model, id2tok, blank_id, word_delim = build_wav2vec2_from_hf_safetensors(model_dir)
    n_params = sum(p.numel() for p in model.parameters())
    load_time = time.perf_counter() - t_load0
    print(f"Loaded in {load_time:.2f}s | params={n_params/1e6:.1f}M | blank_id={blank_id}")

    torch.set_num_threads(6)
    wav_key = "wav_16k" if mode == "16k" else "wav_8k_tel"
    results = []
    refs, refs_dev, hyps = [], [], []
    total_audio = 0.0
    total_infer = 0.0

    with torch.inference_mode():
        for i, item in enumerate(manifest):
            wav_path = item[wav_key]
            dur = item["duration_s"]
            audio, sr = sf.read(wav_path)
            if audio.ndim == 2:
                audio = audio.mean(axis=1)
            if sr != 16000:
                audio = resample_poly(audio, 16000, sr)
            audio = audio.astype(np.float32)
            # Zero-mean unit-variance normalization (Wav2Vec2FeatureExtractor default)
            audio = (audio - audio.mean()) / (audio.std() + 1e-7)
            inp = torch.from_numpy(audio).unsqueeze(0)

            t0 = time.perf_counter()
            emissions, _ = model(inp)
            text = ctc_greedy_decode(emissions, id2tok, blank_id, word_delim)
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
        "model": "sumanpaudel1997/nepali-asr-indicwav2vec (FP32 CPU)",
        "params": f"~{n_params/1e6:.1f}M",
        "disk_mb": 377.8,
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
    out_path = os.path.join("stt_bench", f"results_indicwav2vec_{mode}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n=== IndicWav2Vec CTC ({mode}) SUMMARY ===")
    print(f"Samples: {len(manifest)} | Total audio: {total_audio:.1f}s | Infer: {total_infer:.1f}s | RTF: {overall_rtf:.3f}x")
    print(f"Corpus WER(mixed): {cm['wer_pct']:.2f}% | CER(mixed): {cm['cer_pct']:.2f}%")
    print(f"Corpus WER(dev)  : {cm_dev['wer_pct']:.2f}% | CER(dev)  : {cm_dev['cer_pct']:.2f}%")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "16k"
    max_s = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    run_benchmark(mode=mode, max_samples=max_s)
