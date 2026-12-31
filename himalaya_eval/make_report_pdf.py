import html
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(r"d:\Ashok\_AI\work\localagent")
EVAL_JSON = ROOT / "himalaya_eval" / "eval_himalaya-gemma4_e2b_16384.json"
HTML_OUT = ROOT / "himalaya_eval" / "report.html"
PDF_OUT = ROOT / "Himalaya_vs_Native_Gemma4_E2B_Report.pdf"

data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
tests = data["tests"]


def esc(s: object) -> str:
    return html.escape(str(s))


rag_rows = []
for item in tests["rag"]:
    ret = "<br>".join(f"• {esc(r)}" for r in item["retrieved"])
    issues = "NONE" if not item["style_issues"] else ", ".join(esc(x) for x in item["style_issues"])
    rag_rows.append(
        f"""
        <tr>
          <td><b>{esc(item['query'])}</b></td>
          <td class="small muted">{ret}</td>
          <td>{esc(item['answer']).replace(chr(10), '<br>')}</td>
          <td class="num">{item['elapsed_ms']:.0f} ms<br><span class="muted">{item['tok_per_s']} tok/s</span></td>
          <td class="center"><span class="badge ok">{issues}</span></td>
        </tr>
        """
    )

tool_rows = []
for item in tests["tool_calling"]:
    if item["has_native_tool_call"]:
        tc = json.dumps(item["tool_calls"], ensure_ascii=False)
        badge = '<span class="badge ok">PASS</span>'
        out_html = f'<pre class="code">{esc(tc)}</pre>'
    else:
        badge = '<span class="badge warn">MISS</span>'
        out_html = f'<span class="muted">No tool call emitted:</span> {esc(item["fallback_content"])}'
    tool_rows.append(
        f"""
        <tr>
          <td><b>{esc(item['query'])}</b></td>
          <td>{out_html}</td>
          <td class="num">{item['elapsed_ms']:.0f} ms</td>
          <td class="center">{badge}</td>
        </tr>
        """
    )

hall_rows = []
for item in tests["hallucination"]:
    ret = "<br>".join(f"• {esc(r)}" for r in item["retrieved"])
    hall_rows.append(
        f"""
        <tr>
          <td><b>{esc(item['query'])}</b></td>
          <td class="small muted">{ret}</td>
          <td>{esc(item['answer']).replace(chr(10), '<br>')}</td>
          <td class="num">{item['elapsed_ms']:.0f} ms</td>
        </tr>
        """
    )

inst_rows = []
for item in tests["instruction_following"]:
    issues = "NONE" if not item["style_issues"] else ", ".join(esc(x) for x in item["style_issues"])
    inst_rows.append(
        f"""
        <tr>
          <td><span class="tag">{esc(item['tag'])}</span></td>
          <td><b>{esc(item['query'])}</b></td>
          <td>{esc(item['answer']).replace(chr(10), '<br>')}</td>
          <td class="num">{item['elapsed_ms']:.0f} ms</td>
          <td class="center"><span class="badge ok">{issues}</span></td>
        </tr>
        """
    )

html_doc = f"""<!DOCTYPE html>
<html lang="ne">
<head>
<meta charset="UTF-8">
<title>Himalaya Gemma 4 E2B vs Native Gemma 4 E2B — Evaluation Report</title>
<style>
  @page {{ size: A4; margin: 8mm 9mm; }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Segoe UI", "Nirmala UI", "Mangal", sans-serif;
    color: #0f172a;
    margin: 0;
    padding: 0;
    font-size: 8.6pt;
    line-height: 1.32;
  }}
  h1 {{ font-size: 14.5pt; margin: 0 0 2px 0; color: #0f172a; }}
  .sub {{ font-size: 7.9pt; color: #475569; margin: 0 0 6px 0; padding-bottom: 5px; border-bottom: 2px solid #1d4ed8; }}
  h2 {{ font-size: 9.8pt; color: #1d4ed8; margin: 8px 0 3px 0; page-break-after: avoid; }}
  p {{ margin: 3px 0 4px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 5px; font-size: 7.7pt; }}
  th {{ background: #0f172a; color: #fff; text-align: left; padding: 3.5px 5px; font-weight: 600; }}
  th.blue {{ background: #1d4ed8; }}
  td {{ border: 1px solid #cbd5e1; padding: 3.5px 5px; vertical-align: top; }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  tr.hl td {{ background: #ecfdf5 !important; }}
  .num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .center {{ text-align: center; }}
  .muted {{ color: #475569; }}
  .small {{ font-size: 7.7pt; }}
  .badge {{
    display: inline-block;
    padding: 2px 6px;
    border-radius: 999px;
    font-size: 7.3pt;
    font-weight: 700;
  }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .tag {{
    display: inline-block;
    background: #eff6ff;
    color: #1e40af;
    border: 1px solid #bfdbfe;
    border-radius: 4px;
    padding: 1px 5px;
    font-size: 7.3pt;
    font-family: Consolas, monospace;
  }}
  pre.code {{
    margin: 0;
    padding: 4px 6px;
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    font-family: Consolas, monospace;
    font-size: 7pt;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  .box {{
    background: #ecfdf5;
    border: 1px solid #6ee7b7;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 8.3pt;
    margin-top: 8px;
    page-break-inside: avoid;
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin: 6px 0 8px 0;
  }}
  .card {{
    background: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 8pt;
  }}
  .pb {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>Himalaya Gemma 4 E2B vs Native Gemma 4 E2B</h1>
<div class="sub">
  Standalone Text-to-Text Evaluation (No STT / No TTS) &nbsp;|&nbsp; Qdrant In-Memory RAG (55 Sundarharaicha Citizen Charter 2081 Services) &nbsp;|&nbsp; RTX 3050 Laptop (4 GB VRAM) &nbsp;|&nbsp; Dec 30, 2026
</div>

<h2>1. Configuration &amp; Stack Used</h2>
<div class="meta-grid">
  <div class="card">
    <b>Fine-Tuned Model Tested</b><br>
    Repo: <code>himalaya-ai/himalaya-gemma-4-e2b-it-gguf</code><br>
    File: <code>himalaya_gemma_4_q4_k_m.gguf</code> (3.43 GB, Q4_K_M)<br>
    Training: Full-parameter SFT (~125k steps), 50/50 Nepali + OpenHermes-2.5<br>
    Ollama Tag: <code>himalaya-gemma4:e2b</code> (<code>RENDERER gemma4</code>, <code>PARSER gemma4</code>)<br>
    Settings: <code>num_ctx=16384</code>, <code>think=false</code>, <code>temp=0.25</code>
  </div>
  <div class="card">
    <b>Retrieval &amp; Native Baseline</b><br>
    Vector DB: <b>Qdrant</b> (<code>:memory:</code>, cosine similarity, 512-dim title-weighted vectors)<br>
    Knowledge Base: 55 official services (<code>services_extracted.json</code>)<br>
    Baseline: Native <code>gemma4:e2b</code> (Ollama Q4_K_M, <code>num_ctx=2048</code>, <code>think=false</code>)<br>
    Hardware: Ryzen 5 5600H + RTX 3050 Laptop (4096 MiB VRAM)<br>
    Eval Script: <code>himalaya_eval/eval_suite.py</code>
  </div>
</div>

<h2>2. Head-to-Head: Himalaya Gemma 4 E2B vs Native Gemma 4 E2B</h2>
<table>
  <thead>
    <tr>
      <th>Metric</th>
      <th class="blue">himalaya-gemma4:e2b (Q4_K_M)</th>
      <th>Native gemma4:e2b (Q4_K_M)</th>
      <th>Winner / Notes</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Context Window Tested</b></td>
      <td><b>16,384 tokens (16K)</b></td>
      <td>2,048 tokens (2K)</td>
      <td>Himalaya fits 8× larger context in 4 GB VRAM</td>
    </tr>
    <tr>
      <td><b>GPU Placement (Ollama)</b></td>
      <td><b>100% GPU</b> (<code>llamacpp</code>)</td>
      <td><b>100% GPU</b> (<code>llamacpp</code>)</td>
      <td>Tie — zero CPU offload for both</td>
    </tr>
    <tr class="hl">
      <td><b>VRAM Used / Free (4096 MiB)</b></td>
      <td><b>2,022–2,203 MiB</b> (~1.76–1.94 GB free)</td>
      <td>2,775 MiB (~1.16 GB free)</td>
      <td><b>Himalaya</b> (~570–750 MiB lighter; no vision/audio projector)</td>
    </tr>
    <tr class="hl">
      <td><b>Generation Speed</b></td>
      <td><b>41.0 – 49.7 tok/s</b></td>
      <td>~32.0 tok/s</td>
      <td><b>Himalaya (~1.4–1.5× faster)</b></td>
    </tr>
    <tr>
      <td><b>Warm Turn Latency</b></td>
      <td><b>0.56 – 3.73 s</b> (avg ~1.7 s)</td>
      <td>1.03 – 7.29 s (avg ~3.9 s)</td>
      <td><b>Himalaya</b> (snappier talking-style answers)</td>
    </tr>
    <tr>
      <td><b>Qdrant RAG Accuracy</b></td>
      <td><b>4/4 accurate</b> (title-weighted Qdrant)</td>
      <td>Strong when context matches</td>
      <td>Tie (both depend on retrieval quality)</td>
    </tr>
    <tr>
      <td><b>Native Tool Calling</b></td>
      <td><b>3/3 native structured calls</b> (~636–750 ms)</td>
      <td>Not tested in native suite</td>
      <td><b>Himalaya</b> (100% pass with single tool prompt)</td>
    </tr>
    <tr>
      <td><b>Talking-Style Nepali</b></td>
      <td><b>Clean, natural, 0 markdown/bullets</b></td>
      <td>Slightly more formal/bookish</td>
      <td><b>Himalaya</b> (trained on Nepali SFT dataset)</td>
    </tr>
    <tr class="hl">
      <td><b>Hallucination Trap Check</b></td>
      <td><b>3/3 clean</b> (0 invented fees/services)</td>
      <td>Clean refusal on weather/joke</td>
      <td><b>100% pass</b> with stopword + score gate</td>
    </tr>
  </tbody>
</table>

<h2>3. Test 1 — Qdrant RAG + Simple Talking-Style Nepali (Full Outputs)</h2>
<table>
  <thead>
    <tr>
      <th style="width:20%;">User Question</th>
      <th style="width:19%;">Retrieved (Qdrant Top-2)</th>
      <th style="width:41%;">Himalaya Gemma 4 E2B Response</th>
      <th style="width:11%;">Speed</th>
      <th style="width:9%;">Style</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rag_rows)}
  </tbody>
</table>

<div class="pb"></div>

<h2>4. Test 2 — Native Tool Calling (<code>lookup_service</code> / <code>check_fee</code>)</h2>
<table>
  <thead>
    <tr>
      <th style="width:27%;">User Question</th>
      <th style="width:52%;">Model Output / Native <code>tool_calls</code></th>
      <th style="width:11%;">Latency</th>
      <th style="width:10%;">Result</th>
    </tr>
  </thead>
  <tbody>
    {''.join(tool_rows)}
  </tbody>
</table>

<h2>5. Test 3 — Hallucination Resistance (Trap Questions)</h2>
<table>
  <thead>
    <tr>
      <th style="width:24%;">Trap Question</th>
      <th style="width:20%;">Retrieved (Qdrant Top-2)</th>
      <th style="width:45%;">Himalaya Gemma 4 E2B Response</th>
      <th style="width:11%;">Latency</th>
    </tr>
  </thead>
  <tbody>
    {''.join(hall_rows)}
  </tbody>
</table>
<p class="small muted">
  <b>How 100% Pass Was Achieved:</b> (1) Nepali stopword filtering + title-weighted vectors in Qdrant so valid queries like <i>घरनक्सा पास</i> retrieve precisely, (2) Qdrant cosine <code>score_threshold=0.25</code> returning <i>“उपलब्ध छैन”</i> when no charter service matches, and (3) a single unambiguous <code>lookup_service</code> tool with a strict tool-first system prompt.
</p>

<h2>6. Test 4 — Instruction Following (Refusals &amp; Spoken Style)</h2>
<table>
  <thead>
    <tr>
      <th style="width:15%;">Check</th>
      <th style="width:25%;">Prompt</th>
      <th style="width:40%;">Himalaya Gemma 4 E2B Response</th>
      <th style="width:11%;">Latency</th>
      <th style="width:9%;">Style</th>
    </tr>
  </thead>
  <tbody>
    {''.join(inst_rows)}
  </tbody>
</table>

<h2>7. Raw Runtime Verification (Ollama &amp; GPU)</h2>
<pre class="code">{esc(data['ollama_ps'])}

{esc(data['nvidia_smi'])}</pre>

<div class="box">
  <b>Verdict &amp; Production Recommendation</b><br>
  • <b>Winner for Nepali Text / Voice Agents:</b> <b><code>himalaya-gemma4:e2b</code> (Q4_K_M, 16K context)</b> — uses ~570–750 MiB <b>less VRAM</b> than native <code>gemma4:e2b</code> even at 8× the context window, runs <b>~1.4–1.5× faster (42–50 tok/s, 100% GPU)</b>, produces cleaner talking-style Nepali with zero markdown, and emits native structured tool calls.<br>
  • <b>Two production upgrades before shipping:</b> (1) Replace the lightweight hashed vector in Qdrant with real multilingual dense embeddings (e.g., <code>BAAI/bge-m3</code> or <code>paraphrase-multilingual-MiniLM-L12-v2</code>), and (2) enforce a minimum Qdrant similarity score threshold so off-domain traps (e.g., driving license / passport) never pull unrelated charter entries into context.
</div>

</body>
</html>
"""

HTML_OUT.write_text(html_doc, encoding="utf-8")
print("Wrote HTML:", HTML_OUT)

# Find Chrome or Edge for crisp native Devanagari PDF rendering
candidates = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
browser = next((c for c in candidates if os.path.exists(c)), None)
if not browser:
    raise RuntimeError("Neither Chrome nor Edge found for PDF export.")

cmd = [
    browser,
    "--headless=new",
    "--disable-gpu",
    "--no-pdf-header-footer",
    f"--print-to-pdf={PDF_OUT}",
    HTML_OUT.as_uri(),
]
res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
print("Browser:", browser, "| exit:", res.returncode)
if PDF_OUT.exists():
    print(f"PDF READY: {PDF_OUT} ({PDF_OUT.stat().st_size/1024:.1f} KB)")
else:
    print("STDERR:", res.stderr)
