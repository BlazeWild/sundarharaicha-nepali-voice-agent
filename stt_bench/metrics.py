import re
import unicodedata


def normalize_text(text: str) -> str:
    """Normalize Nepali (Devanagari) and English text for fair WER/CER scoring."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    # Replace Nepali danda and common punctuation with spaces
    text = re.sub(r"[।,.;:!?\"'()\[\]{}<>\-–—/\\|@#$%^&*_+=~`]", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _levenshtein(seq1, seq2) -> int:
    m, n = len(seq1), len(seq2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        s1 = seq1[i - 1]
        for j in range(1, n + 1):
            cost = 0 if s1 == seq2[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev, curr = curr, prev
    return prev[n]


def wer(ref: str, hyp: str) -> float:
    r = normalize_text(ref).split()
    h = normalize_text(hyp).split()
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 1.0
    return _levenshtein(r, h) / len(r)


def cer(ref: str, hyp: str) -> float:
    r = list(normalize_text(ref).replace(" ", ""))
    h = list(normalize_text(hyp).replace(" ", ""))
    if len(r) == 0:
        return 0.0 if len(h) == 0 else 1.0
    return _levenshtein(r, h) / len(r)


def corpus_metrics(refs: list[str], hyps: list[str]) -> dict:
    assert len(refs) == len(hyps)
    word_errs = 0
    word_total = 0
    char_errs = 0
    char_total = 0
    for r, h in zip(refs, hyps):
        rn = normalize_text(r)
        hn = normalize_text(h)
        rw = rn.split()
        hw = hn.split()
        word_errs += _levenshtein(rw, hw)
        word_total += max(len(rw), 1) if rw else 0
        rc = list(rn.replace(" ", ""))
        hc = list(hn.replace(" ", ""))
        char_errs += _levenshtein(rc, hc)
        char_total += len(rc)
    return {
        "wer_pct": 100.0 * word_errs / word_total if word_total else 0.0,
        "cer_pct": 100.0 * char_errs / char_total if char_total else 0.0,
        "word_errs": word_errs,
        "word_total": word_total,
        "char_errs": char_errs,
        "char_total": char_total,
    }
