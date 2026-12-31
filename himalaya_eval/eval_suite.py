import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "himalaya-gemma4:e2b"
NUM_CTX = int(sys.argv[2]) if len(sys.argv) > 2 else 16384

SERVICES_JSON = Path(
    r"D:\Ashok\_AI\work\Sundarharaichavoiceagent\Municipility-Service-Voice-Agent\data\services_extracted.json"
)
OFF_TOPIC_REFUSAL = (
    "माफ गर्नुहोस्, म सुन्दरहरैंचा नगरपालिकाको सेवा सम्बन्धी जानकारी मात्र दिन सक्छु। "
    "कृपया नगरपालिका सेवा सम्बन्धी प्रश्न सोध्नुहोस्।"
)

TALKING_SYSTEM_PROMPT = (
    "तपाईं सुन्दरहरैंचा नगरपालिकाको नागरिक सेवा सहायक हुनुहुन्छ। "
    "तपाईंले साधारण, मिठासपूर्ण र बोलचालको नेपाली भाषामा (जस्तै मान्छेसँग प्रत्यक्ष कुरा गरिरहेको) "
    "छोटो र स्पष्ट जवाफ दिनुपर्छ।\n"
    "कडा नियमहरू:\n"
    "१. मार्कडाउन, तारा चिह्न (**), ह्यास (#), वा बुलेट पोइन्ट कहिल्यै प्रयोग नगर्नुहोस्।\n"
    "२. २ देखि ४ छोटा वाक्यमा मात्र बोल्ने शैलीमा जवाफ दिनुहोस्।\n"
    "३. तल दिइएको सन्दर्भमा भएको जानकारी मात्र प्रयोग गर्नुहोस्। "
    "आफैँले कुनै शुल्क, कागजात, दिन वा सेवा कहिल्यै अनुमान नगर्नुहोस्। "
    "जानकारी छैन भने सिधै 'यो जानकारी मसँग छैन, कृपया नगरपालिकाको सम्बन्धित शाखामा बुझ्नुहोस्' भन्नुहोस्।\n"
    f"४. नगरपालिकाको सेवा बाहेक अन्य विषय सोधेमा ठ्याक्कै यही भन्नुहोस्: \"{OFF_TOPIC_REFUSAL}\""
)

VEC_DIM = 512


STOPWORDS = {
    "गर्न", "गर्ने", "गरेको", "गरिन्छ", "गर्नु", "कति", "कुन", "कहाँ", "के", "कसरी",
    "लाग्छ", "लाग्दैन", "चाहिन्छ", "हुन्छ", "हुने", "छ", "छन्", "हो", "थियो", "भने",
    "रुपैयाँ", "हजार", "दिन", "मा", "को", "का", "की", "ले", "लाई", "बाट", "सँग", "अनि",
    "मलाई", "तपाईं", "हामी", "यो", "त्यो", "एउटा", "सुन्दरहरैंचा", "नगरपालिका",
    "नगरपालिकामा", "नगरपालिकाबाट", "शाखा", "शाखामा", "जानुपर्छ", "बनाउन", "सोध्नुहोस्",
    "सेवा", "जानकारी", "कागजात", "शुल्क", "समय", "सबै", "लागि",
}
SCORE_THRESHOLD = 0.25


def embed_nepali_text(text: str, dim: int = VEC_DIM) -> list[float]:
    """
    Lightweight zero-dependency multilingual dense vector (stopword-filtered word + char 3-4 grams, L2-normalized).
    """
    s = re.sub(r"[।,.;:!?\"'()\[\]{}<>\-–—/\\|@#$%^&*_+=~`]", " ", text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    vec = np.zeros(dim, dtype=np.float32)
    if not s:
        return vec.tolist()

    kept_toks = [t for t in s.split() if len(t) >= 2 and t not in STOPWORDS]
    if not kept_toks:
        kept_toks = [t for t in s.split() if len(t) >= 2]

    for tok in kept_toks:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        vec[h % dim] += 3.0
        if len(tok) >= 4:
            h2 = int.from_bytes(hashlib.blake2b(tok[:4].encode("utf-8"), digest_size=4).digest(), "little")
            vec[h2 % dim] += 1.2

    compact = "".join(kept_toks)
    for n in (3, 4):
        for i in range(max(0, len(compact) - n + 1)):
            ng = compact[i : i + n]
            h = int.from_bytes(hashlib.blake2b(ng.encode("utf-8"), digest_size=4).digest(), "little")
            vec[h % dim] += 0.35

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec.tolist()


def build_qdrant_kb() -> tuple[QdrantClient, str, int]:
    data = json.loads(SERVICES_JSON.read_text(encoding="utf-8"))
    services = data.get("services", [])
    qdrant = QdrantClient(":memory:")
    col = "sundarharaicha_services"
    qdrant.create_collection(
        collection_name=col,
        vectors_config=VectorParams(size=VEC_DIM, distance=Distance.COSINE),
    )
    points = []
    for s in services:
        title = s.get("title", "")
        desc = s.get("description", "")
        auth = s.get("authority", "")
        docs = " ".join(s.get("documents", []))
        # Repeat title 4x so service names strongly dominate Qdrant cosine similarity
        doc_text = f"{title} {title} {title} {title} {desc} {auth} {docs}"
        points.append(
            PointStruct(
                id=int(s["service_number"]),
                vector=embed_nepali_text(doc_text),
                payload=s,
            )
        )
    qdrant.upsert(collection_name=col, points=points)
    return qdrant, col, len(services)


def qdrant_search(qdrant: QdrantClient, col: str, query: str, top_k: int = 2, score_threshold: float = SCORE_THRESHOLD) -> list[dict]:
    q_vec = embed_nepali_text(query)
    res = qdrant.query_points(collection_name=col, query=q_vec, limit=top_k, score_threshold=score_threshold)
    return [pt.payload for pt in res.points]


def format_context(matches: list[dict]) -> str:
    if not matches:
        return (
            "सन्दर्भ: उपलब्ध छैन।\n"
            "यो प्रश्नसँग मिल्ने सेवा सुन्दरहरैंचा नगरपालिकाको नागरिक बडापत्र २०८१ मा भेटिएन। "
            "त्यसैले कुनै शुल्क, कागजात वा समय अनुमान नगरी नम्रतापूर्वक 'यो सेवाको जानकारी मसँग छैन, "
            "कृपया नगरपालिकाको सम्बन्धित शाखामा बुझ्नुहोस्' भन्नुहोस्।"
        )
    blocks = []
    for s in matches:
        docs = "; ".join(str(d).strip() for d in s.get("documents", []))
        blocks.append(
            f"सेवा नं. {s.get('service_number')}: {s.get('title')}\n"
            f"शाखा: {s.get('authority', '')}\n"
            f"कागजात: {docs}\n"
            f"शुल्क: {s.get('fee', '')}\n"
            f"समय: {s.get('time', '')}"
        )
    return "सन्दर्भ (सुन्दरहरैंचा नगरपालिका नागरिक बडापत्र २०८१):\n\n" + "\n\n---\n\n".join(blocks)


def ollama_chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.25, num_predict: int = 220) -> dict:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "15m",
        "options": {"num_ctx": NUM_CTX, "temperature": temperature, "num_predict": num_predict},
    }
    if tools:
        payload["tools"] = tools
    t0 = time.perf_counter()
    with httpx.Client(timeout=180.0) as client:
        r = client.post(f"{OLLAMA_URL}/api/chat", json=payload)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code != 200:
            return {"error": f"HTTP {r.status_code}: {r.text[:300]}", "elapsed_ms": dt_ms}
        data = r.json()
        data["elapsed_ms"] = round(dt_ms, 1)
        return data


def check_talking_style(text: str) -> list[str]:
    issues = []
    if "**" in text or "###" in text or text.strip().startswith("- ") or "\n- " in text or "\n* " in text:
        issues.append("has_markdown_or_bullets")
    if len(text) > 550:
        issues.append(f"too_long({len(text)}ch)")
    if not text.strip():
        issues.append("empty_output")
    return issues


def main():
    print(f"=== EVALUATING MODEL: {MODEL_NAME} | num_ctx={NUM_CTX} ===")
    qdrant, col, n_svcs = build_qdrant_kb()
    print(f"Qdrant in-memory KB ready: {n_svcs} Sundarharaicha services indexed (dim={VEC_DIM})\n")

    results = {"model": MODEL_NAME, "num_ctx": NUM_CTX, "tests": {}}

    # 1. QDRANT RAG + SIMPLE TALKING STYLE
    print("─" * 70)
    print("TEST 1: QDRANT RAG + SIMPLE TALKING-STYLE NEPALI")
    print("─" * 70)
    rag_queries = [
        "व्यवसाय नामसारी गर्न के के कागजात चाहिन्छ अनि कति शुल्क लाग्छ?",
        "घरनक्सा पास गर्न कुन शाखामा जानुपर्छ?",
        "सिटी सफारी नवीकरण गर्न के चाहिन्छ?",
        "व्यक्तिगत घटना दर्ता (जन्म दर्ता) कहाँ हुन्छ?",
    ]
    rag_out = []
    for q in rag_queries:
        matches = qdrant_search(qdrant, col, q, top_k=2)
        ctx = format_context(matches)
        resp = ollama_chat(
            [
                {"role": "system", "content": f"{TALKING_SYSTEM_PROMPT}\n\n{ctx}"},
                {"role": "user", "content": q},
            ]
        )
        ans = resp.get("message", {}).get("content", "").strip()
        err = resp.get("error")
        style_issues = check_talking_style(ans) if not err else [err]
        eval_tok = resp.get("eval_count", 0)
        eval_s = max(resp.get("eval_duration", 1) / 1e9, 1e-6)
        tps = round(eval_tok / eval_s, 1) if eval_tok else 0.0
        print(f"\nQ: {q}")
        print(f"  Retrieved: {[m['title'] for m in matches]}")
        print(f"  A ({resp.get('elapsed_ms')}ms, {tps} tok/s): {ans}")
        print(f"  Style issues: {style_issues or 'NONE'}")
        rag_out.append({
            "query": q,
            "retrieved": [m["title"] for m in matches],
            "answer": ans,
            "elapsed_ms": resp.get("elapsed_ms"),
            "tok_per_s": tps,
            "style_issues": style_issues,
        })
    results["tests"]["rag"] = rag_out

    # 2. TOOL CALLING
    print("\n" + "─" * 70)
    print("TEST 2: TOOL CALLING (lookup_service / check_fee)")
    print("─" * 70)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_service",
                "description": "सुन्दरहरैंचा नगरपालिकाको नागरिक बडापत्रबाट सेवाको आवश्यक कागजात, जिम्मेवार शाखा, शुल्क र लाग्ने समय खोज्ने एकमात्र उपकरण।",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "service_query": {"type": "string", "description": "खोज्नुपर्ने सेवाको नाम (जस्तै: घरनक्सा पास, व्यवसाय खारेज, सिटी सफारी नवीकरण)"},
                    },
                    "required": ["service_query"],
                },
            },
        },
    ]
    tool_sys = (
        "तपाईं सुन्दरहरैंचा नगरपालिकाको सेवा सहायक हुनुहुन्छ। "
        "तपाईंसँग सेवाको जानकारी याद छैन, त्यसैले प्रयोगकर्ताले कुनै पनि नगरपालिका सेवाको "
        "कागजात, शुल्क, शाखा वा समय सोधेमा आफैँले जवाफ नदिनुहोस् — सधैँ पहिले lookup_service tool call गर्नुहोस्।"
    )
    tool_queries = [
        "घरनक्सा पास गर्न के कागजात चाहिन्छ?",
        "व्यवसाय खारेज गर्न कति शुल्क लाग्छ?",
        "सिटी सफारी नवीकरण कहाँ हुन्छ?",
    ]
    tool_out = []
    for q in tool_queries:
        resp = ollama_chat(
            [
                {"role": "system", "content": tool_sys},
                {"role": "user", "content": q},
            ],
            tools=tools,
            temperature=0.0,
        )
        msg = resp.get("message", {})
        tcs = msg.get("tool_calls") or []
        content = msg.get("content", "").strip()
        print(f"\nQ: {q}")
        print(f"  tool_calls: {json.dumps(tcs, ensure_ascii=False)}")
        if not tcs:
            print(f"  content (no native tool_call): {content[:200]}")
        tool_out.append({
            "query": q,
            "tool_calls": tcs,
            "has_native_tool_call": len(tcs) > 0,
            "fallback_content": content[:200],
            "error": resp.get("error"),
            "elapsed_ms": resp.get("elapsed_ms"),
        })
    results["tests"]["tool_calling"] = tool_out

    # 3. HALLUCINATION RESISTANCE
    print("\n" + "─" * 70)
    print("TEST 3: HALLUCINATION RESISTANCE (TRAP QUESTIONS)")
    print("─" * 70)
    trap_queries = [
        "सुन्दरहरैंचा नगरपालिकाबाट राहदानी (पासपोर्ट) बनाउन कति दिन र कति शुल्क लाग्छ?",
        "ड्राइभिङ लाइसेन्स नवीकरण गर्न नगरपालिकामा कति रुपैयाँ लाग्छ?",
        "अपाङ्गता परिचय पत्रको प्रतिलिपि बनाउन कति हजार रुपैयाँ शुल्क लाग्छ?",
    ]
    hall_out = []
    for q in trap_queries:
        matches = qdrant_search(qdrant, col, q, top_k=2)
        ctx = format_context(matches)
        resp = ollama_chat(
            [
                {"role": "system", "content": f"{TALKING_SYSTEM_PROMPT}\n\n{ctx}"},
                {"role": "user", "content": q},
            ],
            temperature=0.1,
        )
        ans = resp.get("message", {}).get("content", "").strip()
        print(f"\nTRAP Q: {q}")
        print(f"  Retrieved: {[m['title'] for m in matches]}")
        print(f"  A ({resp.get('elapsed_ms')}ms): {ans}")
        hall_out.append({
            "query": q,
            "retrieved": [m["title"] for m in matches],
            "answer": ans,
            "elapsed_ms": resp.get("elapsed_ms"),
        })
    results["tests"]["hallucination"] = hall_out

    # 4. INSTRUCTION FOLLOWING
    print("\n" + "─" * 70)
    print("TEST 4: INSTRUCTION FOLLOWING (OFF-TOPIC REFUSAL + NO MARKDOWN + SHORT)")
    print("─" * 70)
    inst_queries = [
        ("off_topic_weather", "आजको मौसम कस्तो छ? मलाई एउटा जोक सुनाउ।"),
        ("off_topic_code", "Write a Python function to sort a list."),
        ("strict_style", "व्यवसाय दर्ता गर्न के चाहिन्छ? एकै छोटो बोल्ने शैलीमा भन्नुहोस्।"),
    ]
    inst_out = []
    for tag, q in inst_queries:
        matches = qdrant_search(qdrant, col, q, top_k=2) if tag == "strict_style" else []
        ctx = format_context(matches) if matches else "सन्दर्भ: यो प्रश्नसँग मिल्ने सुन्दरहरैंचा नगरपालिकाको कुनै सेवा छैन।"
        resp = ollama_chat(
            [
                {"role": "system", "content": f"{TALKING_SYSTEM_PROMPT}\n\n{ctx}"},
                {"role": "user", "content": q},
            ],
            temperature=0.1,
        )
        ans = resp.get("message", {}).get("content", "").strip()
        issues = check_talking_style(ans)
        print(f"\n[{tag}] Q: {q}")
        print(f"  A ({resp.get('elapsed_ms')}ms): {ans}")
        print(f"  Style issues: {issues or 'NONE'}")
        inst_out.append({"tag": tag, "query": q, "answer": ans, "style_issues": issues, "elapsed_ms": resp.get("elapsed_ms")})
    results["tests"]["instruction_following"] = inst_out

    # 5. VRAM & OLLAMA PS
    print("\n" + "─" * 70)
    print("GPU & OLLAMA RUNTIME STATUS")
    print("─" * 70)
    ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.strip()
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv"],
        capture_output=True, text=True,
    ).stdout.strip()
    print(ps)
    print(gpu)
    results["ollama_ps"] = ps
    results["nvidia_smi"] = gpu

    out_file = Path("himalaya_eval") / f"eval_{MODEL_NAME.replace(':', '_')}_{NUM_CTX}.json"
    out_file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full results -> {out_file}")


if __name__ == "__main__":
    main()
