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
def generate_portfolio_report_pdf(
    reb_df: pd.DataFrame,
    total_stock_value: float,
    total_portfolio_value: float,
    extra_cash: float,
    weighted_upside: float,
    etf_ratio: int,
    quality_tilt: int,
) -> bytes:
    """
    3번 탭의 리밸런싱 시뮬레이션 결과(reb_df)를 받아
    포트폴리오 통합 배분 및 주문 실행표 PDF 바이트를 반환합니다.
    """
    font_name = _ensure_korean_font()
    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Portfolio Rebalancing & Risk Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PortTitle",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=17,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "PortSub",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#475569"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "PortH2",
        parent=styles["Heading2"],
        fontName=font_name,
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=6,
    )

    story = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    # 1. 헤더
    story.append(Paragraph("PORTFOLIO ALLOCATION & REBALANCING REPORT", sub_style))
    story.append(Paragraph("AI 퀀트 · 펀더멘털 포트폴리오 리밸런싱 실행서", title_style))
    story.append(
        Paragraph(
            f"생성 시각: {now_str} &nbsp;|&nbsp; 코어(ETF) 목표: {etf_ratio}% &nbsp;|&nbsp; 개별주 지속ROE 성향: {quality_tilt}/100",
            sub_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1E3A8A"), spaceAfter=10))

    # 2. 자산 요약 KPI 카드
    expected_profit = total_portfolio_value * weighted_upside / 100.0
    kpi_data = [
        ["기존 주식 평가액", "추가 투입 현금", "총 운용자산", "기대 수익률", "목표가 도달 시 예상수익"],
        [
            f"${total_stock_value:,.2f}",
            f"${extra_cash:,.2f}",
            f"${total_portfolio_value:,.2f}",
            f"{weighted_upside:+.2f}%",
            f"${expected_profit:+,.2f}",
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[35 * mm, 34 * mm, 36 * mm, 33 * mm, 40 * mm])
    kpi_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
            ("FONTNAME", (0, 0), (-1, -1), font_name),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("FONTSIZE", (0, 1), (-1, 1), 10.5),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )
    story.append(kpi_table)
    story.append(Spacer(1, 10))

    # 3. 종목별 리밸런싱 주문 실행표
    story.append(Paragraph("1. 종목별 목표 비중 및 매수/매도 주문표", h2_style))
    sorted_df = reb_df.sort_values(by="AI목표비중(%)", ascending=False)

    table_rows = [["티커", "현재가", "현재비중", "AI목표비중", "조정금액($)", "주문수량", "지속ROE", "AI점수"]]
    for _, r in sorted_df.iterrows():
        adj_amt = float(r.get("조정금액($)", 0.0))
        adj_qty = float(r.get("주문수량(주)", 0.0))
        qty_str = f"+{adj_qty:.1f}주 (매수)" if adj_qty > 0.05 else (f"{adj_qty:.1f}주 (매도)" if adj_qty < -0.05 else "유지")
        roe_val = r.get("추정지속ROE(%)")
        roe_str = f"{float(roe_val):.1f}%" if (roe_val is not None and pd.notna(roe_val) and float(roe_val) > 0) else "-"

        table_rows.append([
            str(r.get("티커", "")),
            f"${float(r.get('현재가($)', 0)):,.2f}",
            f"{float(r.get('현재비중(%)', 0)):.1f}%",
            f"{float(r.get('AI목표비중(%)', 0)):.1f}%",
            f"${adj_amt:+,.2f}",
            qty_str,
            roe_str,
            f"{int(r.get('score', 0))}",
        ])

    order_table = Table(
        table_rows,
        colWidths=[18 * mm, 21 * mm, 20 * mm, 22 * mm, 27 * mm, 32 * mm, 20 * mm, 18 * mm],
    )
    order_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, -1), font_name),
            ("FONTSIZE", (0, 0), (-1, -1), 8.3),
            ("ALIGN", (0, 0), (0, -1), "CENTER"),
            ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    story.append(order_table)

    # 4. 하단 안내
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceAfter=6))
    disclaimer = ParagraphStyle(
        "PortDisclaimer",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=7.5,
        leading=11,
        textColor=colors.HexColor("#64748B"),
    )
    story.append(
        Paragraph(
            "본 리밸런싱 주문표는 AI 스코어, 안전마진, 지속 가능 ROE 및 차트 상관관계 학습 모델을 기반으로 자동 산출되었습니다.",
            disclaimer,
        )
    )

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes