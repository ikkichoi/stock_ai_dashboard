import io
import os
import urllib.request
from datetime import datetime
import pandas as pd

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
)

FONT_CACHE_PATH = os.path.join("/tmp", "NotoSansKR-Regular.ttf")
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/notosanskr/NotoSansKR%5Bwght%5D.ttf"


def _ensure_korean_font() -> str:
    """한글 깨짐 방지를 위해 NotoSansKR 폰트를 로드(필요 시 /tmp에 자동 캐싱)합니다."""
    if "NotoSansKR" in pdfmetrics.getRegisteredFontNames():
        return "NotoSansKR"

    # 로컬 또는 /tmp 캐시 확인
    local_candidates = [
        FONT_CACHE_PATH,
        "NotoSansKR-Regular.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]
    font_path = next((p for p in local_candidates if os.path.exists(p)), None)

    if not font_path:
        try:
            urllib.request.urlretrieve(FONT_URL, FONT_CACHE_PATH)
            font_path = FONT_CACHE_PATH
        except Exception:
            return "Helvetica"

    try:
        pdfmetrics.registerFont(TTFont("NotoSansKR", font_path))
        return "NotoSansKR"
    except Exception:
        return "Helvetica"


def _fmt_num(val, suffix="", prefix="", decimals=1) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    try:
        return f"{prefix}{float(val):,.{decimals}f}{suffix}"
    except Exception:
        return str(val)


def _safe_text(val) -> str:
    if val is None or pd.isna(val):
        return "기록된 내용이 없습니다."
    text = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("\n", "<br/>")


def generate_investment_memo_pdf(company: str, row: pd.Series) -> bytes:
    """
    단일 종목의 최신 분석 스냅샷(pd.Series)을 받아
    기관 리서치 투자 메모(Investment Memo) PDF 바이트를 반환합니다.
    """
    font_name = _ensure_korean_font()
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"{company} ({row.get('ticker', '')}) Investment Memo",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "MemoTitle",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=18,
        leading=24,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "MemoSub",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "MemoH2",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "MemoBody",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=15,
        textColor=colors.HexColor("#1E293B"),
    )
    box_style = ParagraphStyle(
        "MemoBox",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=15,
        textColor=colors.HexColor("#0F172A"),
    )

    story = []

    # 1. 헤더 영역
    ticker = row.get("ticker", "")
    sector = row.get("sector", "N/A")
    updated_at = str(row.get("updated_at", datetime.now().strftime("%Y-%m-%d")))[:16]

    story.append(Paragraph("INSTITUTIONAL EQUITY RESEARCH MEMORANDUM", sub_style))
    story.append(Paragraph(f"{company} ({ticker})", title_style))
    story.append(
        Paragraph(
            f"GICS 섹터: {sector} &nbsp;|&nbsp; 시가총액: {row.get('market_cap') or 'N/A'} &nbsp;|&nbsp; 기준일: {updated_at}",
            sub_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1E3A8A"), spaceAfter=10))

    # 2. 투자의견 & 핵심 요약 카드 표
    upside = row.get("upside_pct")
    upside_str = f"{float(upside):+.1f}%" if (upside is not None and pd.notna(upside)) else "N/A"

    kpi_data = [
        ["투자의견 (Rating)", "AI 투자 스코어", "현재 주가", "Base 적정주가", "안전마진 (괴리율)"],
        [
            str(row.get("opinion", "N/A")),
            f"{row.get('score', 'N/A')} / 100",
            _fmt_num(row.get("close_price"), prefix="$", decimals=2),
            _fmt_num(row.get("base_target"), prefix="$", decimals=2),
            upside_str,
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[35 * mm, 33 * mm, 35 * mm, 36 * mm, 35 * mm])
    kpi_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
            ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#0F172A")),
            ("FONTNAME", (0, 0), (-1, -1), font_name),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("FONTSIZE", (0, 1), (-1, 1), 11),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )
    story.append(kpi_table)
    story.append(Spacer(1, 8))

    # 3. 핵심 투자 결론 (Executive Summary)
    story.append(Paragraph("1. 핵심 투자 결론 (Executive Summary)", h2_style))
    summary_table = Table(
        [[Paragraph(_safe_text(row.get("summary")), box_style)]],
        colWidths=[174 * mm],
    )
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
            ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#93C5FD")),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(summary_table)

    # 4. 12개월 시나리오 밸류에이션 & 펀더멘털 지표
    story.append(Paragraph("2. 재무 팩트 & Owner's Earnings 밸류에이션 매트릭스", h2_style))
    fin_data = [
        ["12개월 목표주가 시나리오", "산출 가치", "핵심 재무 · 현금흐름 지표", "수치"],
        [
            "🐻 Bear (보수적 시나리오)",
            _fmt_num(row.get("bear_target"), prefix="$", decimals=2),
            "GAAP 영업이익률 (OPM)",
            _fmt_num(row.get("gaap_opm"), suffix="%", decimals=1),
        ],
        [
            "🎯 Base (기본 내재가치)",
            _fmt_num(row.get("base_target"), prefix="$", decimals=2),
            "FCF Yield (잉여현금흐름 수익률)",
            _fmt_num(row.get("fcf_yield"), suffix="%", decimals=1),
        ],
        [
            "🐂 Bull (낙관적 시나리오)",
            _fmt_num(row.get("bull_target"), prefix="$", decimals=2),
            "OE Yield (SBC 차감 실질 수익률)",
            _fmt_num(row.get("oe_yield"), suffix="%", decimals=1),
        ],
        [
            "주 평가법 (Valuation Method)",
            str(row.get("valuation_metric") or "N/A"),
            "EV/EBITDA  |  순부채/EBITDA",
            f"{_fmt_num(row.get('ev_ebitda'), suffix='x')}  |  {_fmt_num(row.get('net_debt_ebitda'), suffix='x', decimals=2)}",
        ],
    ]
    fin_table = Table(fin_data, colWidths=[52 * mm, 35 * mm, 52 * mm, 35 * mm])
    fin_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, -1), font_name),
            ("FONTSIZE", (0, 0), (-1, -1), 8.8),
            ("ALIGN", (1, 1), (1, -1), "RIGHT"),
            ("ALIGN", (3, 1), (3, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    story.append(fin_table)

    # 5. DCF 가정 및 회계 정상화 주의사항
    dcf_note = row.get("dcf_assumptions")
    norm_note = row.get("normalization_note")
    if (dcf_note and pd.notna(dcf_note)) or (norm_note and pd.notna(norm_note)):
        story.append(Paragraph("3. 밸류에이션 가정 & 회계 정상화 점검", h2_style))
        if dcf_note and pd.notna(dcf_note):
            story.append(Paragraph(f"• <b>시나리오 가정:</b> {_safe_text(dcf_note)}", body_style))
            story.append(Spacer(1, 3))
        if norm_note and pd.notna(norm_note):
            story.append(Paragraph(f"• <b>회계·자본구조 주의사항:</b> {_safe_text(norm_note)}", body_style))

    # 6. 7단계 기관 리서치 상세 추론 근거
    story.append(Paragraph("4. 7단계 애널리스트 심층 산출 근거 (Detailed Reasoning)", h2_style))
    story.append(Paragraph(_safe_text(row.get("reasoning")), body_style))

    # 7. 하단 면책 문구
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceAfter=6))
    disclaimer = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=7.5,
        leading=11,
        textColor=colors.HexColor("#64748B"),
    )
    story.append(
        Paragraph(
            "본 리포트는 SEC EDGAR 공시 데이터와 AI 펀더멘털 분석 엔진이 자동 생성한 정량·정성 리서치 메모이며, "
            "투자 판단의 최종 책임은 투자자 본인에게 있습니다.",
            disclaimer,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes