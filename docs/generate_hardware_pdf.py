import os
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT_PATH = r"d:\Ashok\_AI\work\localagent\Voice_Agent_Hardware_Guide_Nepal.pdf"

DARK = colors.HexColor("#0f172a")
PRIMARY = colors.HexColor("#1d4ed8")
MUTED = colors.HexColor("#475569")
ALT_ROW = colors.HexColor("#f8fafc")
BORDER = colors.HexColor("#cbd5e1")
BADGE_BG = colors.HexColor("#eff6ff")
REC_BG = colors.HexColor("#ecfdf5")
REC_BORDER = colors.HexColor("#6ee7b7")
IN_STOCK = "#047857"
OUT_STOCK = "#b91c1c"


def link(url: str, label: str) -> str:
    return f'<a href="{url}" color="#1d4ed8"><u>{label}</u></a>'


def stock_tag(text: str, in_stock: bool) -> str:
    c = IN_STOCK if in_stock else OUT_STOCK
    return f'<font color="{c}"><b>{text}</b></font>'


def build_pdf():
    doc = SimpleDocTemplate(
        OUT_PATH,
        pagesize=A4,
        leftMargin=11 * mm,
        rightMargin=11 * mm,
        topMargin=9 * mm,
        bottomMargin=9 * mm,
        title="Nepali Voice Agent — Production Hardware Guide (Nepal)",
        author="Sundarharaicha Voice Agent Project",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "TitleCustom",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14.5,
        leading=17.5,
        textColor=DARK,
        spaceAfter=1,
    )
    s_sub = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.5,
        textColor=MUTED,
        spaceAfter=5,
    )
    s_h2 = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=9.8,
        leading=12,
        textColor=PRIMARY,
        spaceBefore=6,
        spaceAfter=2.5,
    )
    s_body = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.7,
        leading=10.0,
        textColor=DARK,
    )
    s_small = ParagraphStyle(
        "SmallCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=6.9,
        leading=8.8,
        textColor=DARK,
    )
    s_small_bold = ParagraphStyle("SmallBold", parent=s_small, fontName="Helvetica-Bold")
    s_th = ParagraphStyle("TH", parent=s_small, fontName="Helvetica-Bold", textColor=colors.white)
    s_note = ParagraphStyle("Note", parent=s_small, textColor=MUTED)

    story = []

    # Header
    story.append(Paragraph("Production Hardware &amp; Cost Guide — Nepali Voice Agent", s_title))
    story.append(
        Paragraph(
            "Single Concurrent Call  |  STT &amp; TTS on CPU, LLM on GPU  |  Live-Verified Nepal Prices &amp; Product Links (Dec 30, 2026)",
            s_sub,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.2, color=PRIMARY, spaceAfter=5))

    # Section 1: LLM Options ONLY (gemma4:e2b, gemma4:e4b, gemma4:12b)
    story.append(Paragraph("1. Local LLM Options (Q4 / INT4, Single Call, 2K–4K Context)", s_h2))
    llm_data = [
        [
            Paragraph("LLM Model", s_th),
            Paragraph("VRAM / Unified Memory", s_th),
            Paragraph("Minimum GPU / Mac", s_th),
            Paragraph("Notes", s_th),
        ],
        [
            Paragraph("<b>gemma4:e2b</b>", s_small),
            Paragraph("~2.7–3.3 GB", s_small),
            Paragraph("4–6 GB VRAM (or 16 GB Mac)", s_small),
            Paragraph("Fastest local; fits well for focused Charter RAG", s_small),
        ],
        [
            Paragraph("<b>gemma4:e4b</b>", s_small),
            Paragraph("~5.2–6.6 GB", s_small),
            Paragraph("8 GB VRAM (or 16 GB Mac)", s_small),
            Paragraph("Better Nepali fluency &amp; instruction following", s_small),
        ],
        [
            Paragraph("<b>gemma4:12b</b>", s_small),
            Paragraph("~7.5–9.0 GB (+1–2 GB KV)", s_small),
            Paragraph("12 GB VRAM (or 16–24 GB Mac)", s_small),
            Paragraph("Best accuracy &amp; reasoning for complex rules", s_small),
        ],
    ]
    t_llm = Table(llm_data, colWidths=[30 * mm, 42 * mm, 48 * mm, 68 * mm], repeatRows=1)
    t_llm.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(t_llm)
    story.append(Spacer(1, 2.5))
    story.append(
        Paragraph(
            "<b>Is 12 GB VRAM enough for gemma4:12b?</b> Yes — for a single call at 4K–8K context, Q4 weights (~7.5–9 GB) + KV cache (~1–1.5 GB) = <b>~9–10.5 GB total</b>, leaving ~1.5–3 GB headroom on an RTX 3060 12 GB. "
            "You only need <b>16 GB VRAM</b> if you also want to run a heavy expressive GPU TTS (e.g., Chatterbox-Nepali) simultaneously with 12B.",
            s_body,
        )
    )

    # Section 2: Option A — Apple Mac mini (Exact Chrome-verified links)
    story.append(Paragraph("2. Option A — Apple Mac mini (Compact 5×5-inch, Silent, 24/7 Production Appliance)", s_h2))
    mac_data = [
        [
            Paragraph("Model", s_th),
            Paragraph("CPU / GPU / Memory", s_th),
            Paragraph("LLM Fit", s_th),
            Paragraph("Mudita Store (Live Price &amp; Link)", s_th),
            Paragraph("EvoStore (Live Price &amp; Link)", s_th),
        ],
        [
            Paragraph("<b>Mac mini M4</b><br/>16 GB / 256 GB", s_small),
            Paragraph("10C / 10C<br/>~120 GB/s", s_small),
            Paragraph("E2B, E4B<br/>(12B tight)", s_small),
            Paragraph(
                link("https://mudita.com.np/product/mac-mini-m4-16gb-256gb", "NPR 128,999")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
            Paragraph(
                link("https://evostore.com.np/apple/mac/mac-mini/mac-mini-m4-chip-10gpu-16-gb-ram-256gb", "NPR 135,000")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
        ],
        [
            Paragraph("<b>Mac mini M4</b><br/>16 GB / 512 GB", s_small),
            Paragraph("10C / 10C<br/>~120 GB/s", s_small),
            Paragraph("E2B, E4B<br/>(12B tight)", s_small),
            Paragraph(
                link("https://mudita.com.np/product/mac-mini-m4-16gb-512gb", "NPR 164,999")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
            Paragraph('<font color="#64748b">Not listed</font>', s_small),
        ],
        [
            Paragraph("<b>Mac mini M6</b><br/>16 GB / 256 GB", s_small),
            Paragraph("12C / 12C<br/>~170 GB/s, Wi-Fi 7", s_small),
            Paragraph("E2B, E4B,<br/>12B usable", s_small),
            Paragraph(
                link("https://mudita.com.np/product/apple-mac-mini-m6-16gb-256gb", "NPR 151,999")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
            Paragraph(
                link("https://evostore.com.np/apple/mac/mac-mini/mac-mini-m6-16-gb-ram-256-gb", "NPR 169,900")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
        ],
        [
            Paragraph("<b>Mac mini M6</b><br/>16 GB / 512 GB", s_small),
            Paragraph("12C / 12C<br/>~170 GB/s", s_small),
            Paragraph("E2B, E4B,<br/>12B usable", s_small),
            Paragraph(
                link("https://mudita.com.np/product/apple-mac-mini-m6-16gb-512gb", "NPR 202,999")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
            Paragraph(
                link("https://evostore.com.np/apple/mac/mac-mini/mac-mini-m6-512gb", "NPR 215,000")
                + " · "
                + stock_tag("Out of Stock", False),
                s_small,
            ),
        ],
        [
            Paragraph("<b>Mac mini M6</b><br/>24 GB / 512 GB", s_small),
            Paragraph("12C / 12C<br/>~170 GB/s", s_small),
            Paragraph("<b>E2B, E4B, 12B</b><br/>comfortably", s_small),
            Paragraph(
                link("https://mudita.com.np/product/apple-mac-mini-m6-24gb-512gb", "NPR 254,999")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
            Paragraph(
                link("https://evostore.com.np/apple/mac/mac-mini/mac-mini-m6-24gb-ram-512gb-ssd", "NPR 259,900")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
        ],
        [
            Paragraph("<b>Mac mini M5 Pro</b><br/>24 GB / 512 GB", s_small),
            Paragraph("15C / 16C<br/><b>307 GB/s</b>, TB5", s_small),
            Paragraph("<b>E2B, E4B, 12B</b><br/>+ multi-call", s_small),
            Paragraph(
                link("https://mudita.com.np/product/apple-mac-mini-m5-pro-24gb-512gb", "NPR 318,999")
                + " · "
                + stock_tag("In Stock", True),
                s_small,
            ),
            Paragraph(
                link("https://evostore.com.np/apple/mac/mac-mini/mac-mini-m5-pro-24-gb-ram-512-gb", "NPR 319,900")
                + " · "
                + stock_tag("Out of Stock", False),
                s_small,
            ),
        ],
    ]
    t_mac = Table(mac_data, colWidths=[30 * mm, 29 * mm, 25 * mm, 52 * mm, 52 * mm], repeatRows=1)
    t_mac.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
                ("BACKGROUND", (0, 3), (-1, 3), BADGE_BG),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                ("TOPPADDING", (0, 0), (-1, -1), 2.8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.8),
            ]
        )
    )
    story.append(t_mac)

    # Section 3: Option B — NVIDIA GPUs + Base PC (Exact Chrome-verified links)
    story.append(Spacer(1, 2))
    story.append(Paragraph("3. Option B — NVIDIA GPU + Compact PC (Full CUDA &amp; Best Bandwidth per Rupee)", s_h2))
    story.append(
        Paragraph(
            "<b>Add Base PC Tower (~NPR 45,000 – 65,000):</b> Core i5-12400F / Ryzen 5 5600 + H610M/B550M motherboard + 16 GB DDR4 3200MHz + 512 GB NVMe SSD + 550W PSU &amp; compact mATX case.",
            s_small,
        )
    )
    story.append(Spacer(1, 2.5))
    gpu_data = [
        [
            Paragraph("NVIDIA GPU (Verified Product)", s_th),
            Paragraph("VRAM / BW", s_th),
            Paragraph("LLM Fit", s_th),
            Paragraph("GPU Price (NPR)", s_th),
            Paragraph("Full PC Est.", s_th),
            Paragraph("Status", s_th),
        ],
        [
            Paragraph(link("https://hukut.com/gigabyte-geforce-rtx-3050-windforce-oc-6gb", "GIGABYTE RTX 3050 WINDFORCE OC 6GB (Hukut)"), s_small),
            Paragraph("6 GB<br/>~168 GB/s", s_small),
            Paragraph("E2B only", s_small),
            Paragraph("NPR 57,999", s_small),
            Paragraph("~Rs. 1,03k–1,23k", s_small),
            Paragraph(stock_tag("In Stock", True), s_small),
        ],
        [
            Paragraph(link("https://hukut.com/msi-geforce-rtx-3050-gaming-x-8g-price-in-nepal", "MSI RTX 3050 GAMING X 8GB (Hukut)"), s_small),
            Paragraph("8 GB<br/>~224 GB/s", s_small),
            Paragraph("E2B / E4B", s_small),
            Paragraph("NPR 73,000", s_small),
            Paragraph("~Rs. 1,18k–1,38k", s_small),
            Paragraph(stock_tag("In Stock", True), s_small),
        ],
        [
            Paragraph(link("https://hukut.com/msi-geforce-rtx-3060-ventux-3x-12g-ox-price-in-nepal", "MSI RTX 3060 VENTUS 3X 12G OC (Hukut)"), s_small),
            Paragraph("<b>12 GB</b><br/><b>360 GB/s</b>", s_small),
            Paragraph("<b>E2B, E4B, 12B</b>", s_small),
            Paragraph("<b>NPR 77,500</b>", s_small),
            Paragraph("<b>~Rs. 1,23k–1,43k</b>", s_small),
            Paragraph(stock_tag("In Stock", True), s_small),
        ],
        [
            Paragraph(link("https://hukut.com/msi-geforce-rtx-3060-ventus-2x-12g-oc-price-in-nepal", "MSI RTX 3060 VENTUS 2X 12G OC (Hukut)"), s_small),
            Paragraph("<b>12 GB</b><br/><b>360 GB/s</b>", s_small),
            Paragraph("<b>E2B, E4B, 12B</b>", s_small),
            Paragraph("NPR 85,000", s_small),
            Paragraph("~Rs. 1,30k–1,50k", s_small),
            Paragraph(stock_tag("In Stock", True), s_small),
        ],
        [
            Paragraph(link("https://bigbyte.com.np/rtx-3060-12gb-gddr6-dual-fan-graphics-card/", "OCPC RTX 3060 12GB Dual Fan (Bigbyte)"), s_small),
            Paragraph("12 GB<br/>360 GB/s", s_small),
            Paragraph("E2B, E4B, 12B", s_small),
            Paragraph("NPR 57,500", s_small),
            Paragraph("~Rs. 1,03k–1,23k", s_small),
            Paragraph(stock_tag("Out of Stock", False), s_small),
        ],
        [
            Paragraph(link("https://bigbyte.com.np/asus-dual-rtx3060-12gb-dual-oc-graphics/", "ASUS Dual RTX 3060 12GB OC (Bigbyte)"), s_small),
            Paragraph("12 GB<br/>360 GB/s", s_small),
            Paragraph("E2B, E4B, 12B", s_small),
            Paragraph("NPR 69,800", s_small),
            Paragraph("~Rs. 1,15k–1,35k", s_small),
            Paragraph(stock_tag("Out of Stock", False), s_small),
        ],
        [
            Paragraph(link("https://hukut.com/pny-geforce-rtx-4060-price-in-nepal", "PNY RTX 4060 8GB XLR8 VERTO (Hukut)"), s_small),
            Paragraph("8 GB<br/>~272 GB/s", s_small),
            Paragraph("E2B / E4B", s_small),
            Paragraph("NPR 65,000", s_small),
            Paragraph("~Rs. 1,10k–1,30k", s_small),
            Paragraph(stock_tag("Out of Stock", False), s_small),
        ],
        [
            Paragraph(link("https://hukut.com/gigabyte-geforce-rtx-4060-ti-windforce-oc-16g-price-in-nepal", "GIGABYTE RTX 4060 Ti WINDFORCE 16GB (Hukut)"), s_small),
            Paragraph("<b>16 GB</b><br/>~288 GB/s", s_small),
            Paragraph("12B + GPU TTS", s_small),
            Paragraph("NPR 72,999", s_small),
            Paragraph("~Rs. 1,18k–1,38k", s_small),
            Paragraph(stock_tag("Out of Stock", False), s_small),
        ],
        [
            Paragraph(link("https://bigbyte.com.np/zotac-geforce-rtx-4060-ti-amp-spider-man-16gb/", "Zotac RTX 4060 Ti AMP 16GB (Bigbyte)"), s_small),
            Paragraph("<b>16 GB</b><br/>~288 GB/s", s_small),
            Paragraph("12B + GPU TTS", s_small),
            Paragraph("NPR 75,800", s_small),
            Paragraph("~Rs. 1,21k–1,41k", s_small),
            Paragraph(stock_tag("Out of Stock", False), s_small),
        ],
        [
            Paragraph(link("https://bigbyte.com.np/gigabyte-geforce-rtx-4060-ti-16gb-gaming-oc/", "Gigabyte RTX 4060 Ti GAMING OC 16GB (Bigbyte)"), s_small),
            Paragraph("<b>16 GB</b><br/>~288 GB/s", s_small),
            Paragraph("12B + GPU TTS", s_small),
            Paragraph("NPR 76,800", s_small),
            Paragraph("~Rs. 1,22k–1,42k", s_small),
            Paragraph(stock_tag("Out of Stock", False), s_small),
        ],
        [
            Paragraph(link("https://hukut.com/-pny-geforce-rtx-5060-ti-oc-16gb-gddr7-graphics-card-dual-fan", "PNY RTX 5060 Ti OC 16GB GDDR7 (Hukut)"), s_small),
            Paragraph("<b>16 GB</b><br/>~448 GB/s", s_small),
            Paragraph("12B + GPU TTS", s_small),
            Paragraph("NPR 150,000", s_small),
            Paragraph("~Rs. 1,95k–2,15k", s_small),
            Paragraph(stock_tag("Out of Stock", False), s_small),
        ],
    ]
    t_gpu = Table(gpu_data, colWidths=[68 * mm, 21 * mm, 22 * mm, 25 * mm, 28 * mm, 24 * mm], repeatRows=1)
    t_gpu.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), DARK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
                ("BACKGROUND", (0, 3), (-1, 3), REC_BG),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 2.6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
            ]
        )
    )
    story.append(t_gpu)

    # Section 4: Clear Production Recommendation
    story.append(Spacer(1, 7))
    rec_text = (
        "<b>PRODUCTION SUGGESTION (SINGLE CONCURRENT CALL — BASED ON LIVE IN-STOCK OPTIONS)</b><br/>"
        "• <b>Best Value &amp; Fastest Local LLM (In Stock):</b> Compact mATX PC with <b>MSI RTX 3060 VENTUS 3X 12G OC (NPR 77,500, Hukut)</b> "
        "+ Base Tower (~Rs. 45–65k) = <b>~Rs. 1,22,500 – 1,42,500</b>. Its 360 GB/s bandwidth beats both M4 (120 GB/s) and M6 (170 GB/s) on <b>gemma4:12b</b> "
        "and gives full CUDA compatibility for expressive GPU TTS later. <i>(If restocked at Bigbyte, the OCPC/ASUS 3060 12GB or RTX 4060 Ti 16GB are even better value.)</i><br/>"
        "• <b>Best Compact Silent 24/7 Appliance (In Stock):</b> <b>Mac mini M6 16 GB / 256 GB (NPR 151,999, Mudita)</b> — only NPR 23k more than M4 16/256 (NPR 128,999) "
        "while jumping from 10C/120 GB/s to <b>12C/170 GB/s + Wi-Fi 7</b>, silent, ~5–35W, and zero GPU driver upkeep. "
        "Step up to <b>Mac mini M6 24 GB / 512 GB (NPR 254,999)</b> if you want comfortable 12B headroom on Mac.<br/>"
        "• <b>Skip for now:</b> RTX 3050 6GB/8GB (too expensive per GB for Nepal stock vs RTX 3060 12GB at NPR 77,500) and Mac mini M5 Pro (NPR 318,999 — overkill for 1 call)."
    )
    t_rec = Table([[Paragraph(rec_text, s_small)]], colWidths=[188 * mm])
    t_rec.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), REC_BG),
                ("BOX", (0, 0), (-1, -1), 1.0, REC_BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_rec)

    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>Verification Note:</b> Every product link above was opened live in Chrome on Dec 30, 2026 and confirmed to load without 404. "
            "Prices and stock reflect the displayed website listing at verification time and may change with new import batches.",
            s_note,
        )
    )

    doc.build(story)
    print(f"PDF generated: {OUT_PATH} ({os.path.getsize(OUT_PATH)/1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
