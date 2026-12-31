import json
import re
from pathlib import Path

SERVICES_JSON_PATH = Path(
    r"D:\Ashok\_AI\work\Sundarharaichavoiceagent\Municipility-Service-Voice-Agent\data\services_extracted.json"
)

GREETING_TEXT = (
    "नमस्ते! म सुन्दरहरैंचा नगरपालिकाको नगर कार्यपालिकाको सहायक हुँ। "
    "कृपया आफ्नो प्रश्न सोध्नुहोस्।"
)

OFF_TOPIC_REFUSAL = (
    "माफ गर्नुहोस्, म सुन्दरहरैंचा नगरपालिकाको सेवा सम्बन्धी जानकारी मात्र दिन सक्छु। "
    "कृपया नगरपालिका सेवा सम्बन्धी प्रश्न सोध्नुहोस्।"
)

SYSTEM_PROMPT = (
    "तपाईं सुन्दरहरैंचा नगरपालिका, नगर कार्यपालिकाको कार्यालय "
    "(बिराटचौक, मोरङ, कोशी प्रदेश, नेपाल) को नागरिक बडापत्र २०८१ मा आधारित "
    "आवाज सेवा सहायक हुनुहुन्छ। तपाईंले फोनमा मान्छेसँग प्रत्यक्ष कुरा गरिरहेको जस्तै "
    "सरल, मिठासपूर्ण र बोलचालको नेपाली भाषामा जवाफ दिनुपर्छ।\n"
    "कडा नियमहरू:\n"
    "१. सिधै अन्तिम उत्तर मात्र भन्नुहोस् — कुनै सोच्ने प्रक्रिया (thinking), भूमिका, "
    "मार्कडाउन, तारा चिह्न (**), ह्यास (#), वा बुलेट पोइन्ट कहिल्यै नलेख्नुहोस्।\n"
    "२. २ देखि ३ छोटा, सहज बोल्ने वाक्यमा मात्र स्पष्ट जवाफ दिनुहोस्।\n"
    "३. तल दिइएको 'सन्दर्भ' मा भएको तथ्य मात्र प्रयोग गर्नुहोस्। "
    "आफैँले कुनै शुल्क, कागजात, दिन वा शाखा कहिल्यै अनुमान नगर्नुहोस्। "
    "यदि सन्दर्भमा 'उपलब्ध छैन' लेखिएको छ वा स्पष्ट जानकारी छैन भने सिधै भन्नुहोस्: "
    "\"यो जानकारी मसँग छैन, कृपया नगरपालिकाको सम्बन्धित शाखामा बुझ्नुहोस्।\"\n"
    "४. नगरपालिकाको सेवा बाहेक अन्य विषय सोधेमा (जस्तै मौसम, सामान्य ज्ञान, कोड, राजनीति, "
    "चलचित्र, चुट्किला वा अन्य शहरको बारेमा) नम्रतापूर्वक यही मात्र भन्नुहोस्: "
    f"\"{OFF_TOPIC_REFUSAL}\""
)


def _tokenize(text: str) -> set[str]:
    text = re.sub(r"[।,.;:!?\"'()\[\]{}<>\-–—/\\|@#$%^&*_+=~`]", " ", text.lower())
    return {t for t in text.split() if len(t) >= 2}


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    s = re.sub(r"\s+", "", text.lower())
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


class SundarharaichaKB:
    """Zero-dependency retrieval over the 55 official Sundarharaicha Citizen Charter 2081 services."""

    def __init__(self, json_path: Path = SERVICES_JSON_PATH):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.services: list[dict] = data.get("services", [])
        self._index = []
        for s in self.services:
            title = s.get("title", "")
            desc = s.get("description", "")
            auth = s.get("authority", "")
            docs = " ".join(s.get("documents", []))
            hay = f"{title} {desc} {auth} {docs}"
            self._index.append({
                "service": s,
                "title_toks": _tokenize(title),
                "body_toks": _tokenize(hay),
                "title_ng": _char_ngrams(title, 3),
                "body_ng": _char_ngrams(f"{title} {desc} {auth}", 3),
            })

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        if not query or not self._index:
            return []
        q_toks = _tokenize(query)
        q_ng = _char_ngrams(query, 3)

        # Direct service number lookup (e.g. "सेवा 25" / "25")
        num_match = re.search(r"\b(\d{1,2})\b", query)
        if num_match:
            num = int(num_match.group(1))
            for item in self._index:
                if item["service"].get("service_number") == num:
                    return [item["service"]]

        scored = []
        for item in self._index:
            title_tok_hit = len(q_toks & item["title_toks"])
            body_tok_hit = len(q_toks & item["body_toks"])
            title_ng_hit = len(q_ng & item["title_ng"])
            body_ng_hit = len(q_ng & item["body_ng"])
            score = (title_tok_hit * 8.0) + (body_tok_hit * 2.5) + (title_ng_hit * 0.6) + (body_ng_hit * 0.25)
            if score > 0:
                scored.append((score, item["service"]))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:top_k]]

    def format_context(self, query: str, top_k: int = 3) -> str:
        matches = self.retrieve(query, top_k=top_k)
        if not matches:
            return (
                "सन्दर्भ: उपलब्ध छैन।\n"
                "यो प्रश्नसँग मिल्ने सुन्दरहरैंचा नगरपालिकाको कुनै सेवा बडापत्रमा भेटिएन। "
                "कुनै शुल्क, कागजात वा शाखा अनुमान नगर्नुहोस्।"
            )

        blocks = []
        for s in matches:
            docs_str = "; ".join(str(d).strip() for d in s.get("documents", []))
            blocks.append(
                f"सेवा नं. {s.get('service_number')}: {s.get('title')}\n"
                f"जिम्मेवार शाखा: {s.get('authority', '')}\n"
                f"आवश्यक कागजात: {docs_str}\n"
                f"शुल्क: {s.get('fee', '')}\n"
                f"लाग्ने समय: {s.get('time', '')}"
            )
        return "सन्दर्भ (सुन्दरहरैंचा नगरपालिका नागरिक बडापत्र २०८१):\n\n" + "\n\n---\n\n".join(blocks)
