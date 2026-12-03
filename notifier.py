import os
import requests
from datetime import datetime, timezone
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

load_dotenv()

RAW_DB_URL = os.getenv("DATABASE_URL") or ""
DATABASE_URL = RAW_DB_URL.replace("[", "").replace("]", "").strip()
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


def send_telegram_message(message: str, bot_token: str = None, chat_id: str = None) -> tuple[bool, str]:
    token = (bot_token or TELEGRAM_BOT_TOKEN or "").strip()
    cid = str(chat_id or TELEGRAM_CHAT_ID or "").strip()
    if not token or not cid:
        return False, f"Secrets 미인식 (TOKEN 유무: {bool(token)}, CHAT_ID 유무: {bool(cid)})"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": cid,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        if not resp.ok:
            return False, f"텔레그램 API 거절 ({resp.status_code}): {resp.text}"
        return True, "전송 성공"
    except Exception as e:
        return False, f"네트워크 오류: {e}"


def notify_from_dataframe(df, min_score: int = 80, min_upside: float = 15.0, bot_token: str = None, chat_id: str = None) -> tuple[bool, str]:
    """Streamlit 대시보드에서 이미 불러온 DataFrame으로 즉시 텔레그램 리포트 발송"""
    if df is None or df.empty:
        return False, "불러온 종목 데이터가 비어 있습니다."

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    total_count = len(df)

    filtered = df[(df["score"] >= min_score) & (df["upside_pct"] >= min_upside)].copy()
    filtered = filtered.sort_values(by=["score", "upside_pct"], ascending=[False, False]).head(5)

    if filtered.empty:
        msg = (
            f"📊 <b>[S&P 500 OE 리서치 일일 브리핑 - {today_str}]</b>\n\n"
            f"• 누적 분석 완료: <b>{total_count}개</b> 종목\n"
            f"• 기준(스코어 {min_score}점↑ & 안전마진 {min_upside}%↑) 충족 종목이 아직 없습니다."
        )
        return send_telegram_message(msg, bot_token=bot_token, chat_id=chat_id)

    lines = [
        f"🚀 <b>[S&P 500 저평가 1티어 리포트 - {today_str}]</b>",
        f"누적 DB: <b>{total_count}개</b> | 필터: 스코어 {min_score}↑ · 안전마진 {min_upside}%↑\n",
    ]

    for idx, (_, r) in enumerate(filtered.iterrows(), 1):
        lines.append(
            f"<b>{idx}. {r['company']} ({r['ticker']})</b> [{r.get('opinion', '매수')}]\n"
            f"   • 현재가: <code>${float(r['close_price']):.2f}</code> → 목표가: <code>${float(r['base_target']):.2f}</code> (<b>+{float(r['upside_pct']):.1f}%</b>)\n"
            f"   • AI 스코어: <b>{int(r['score'])}점</b> | OPM: {float(r.get('gaap_opm', 0)):.1f}% | FCF수익률: {float(r.get('fcf_yield', 0)):.1f}%\n"
        )

    return send_telegram_message("\n".join(lines), bot_token=bot_token, chat_id=chat_id)


def notify_top_undervalued_stocks(min_score: int = 80, min_upside: float = 15.0):
    if not DATABASE_URL:
        print("❌ DATABASE_URL이 없습니다.")
        return

    engine = create_engine(DATABASE_URL)
    query = text("""
        SELECT ticker, company, sector, close_price, base_target, upside_pct, score, opinion, gaap_opm, fcf_yield
        FROM stock_research
        WHERE score >= :min_score
          AND upside_pct >= :min_upside
        ORDER BY score DESC, upside_pct DESC
        LIMIT 5
    """)

    with engine.connect() as conn:
        rows = conn.execute(query, {"min_score": min_score, "min_upside": min_upside}).fetchall()
        total_count = conn.execute(text("SELECT COUNT(*) FROM stock_research")).scalar()

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if not rows:
        msg = (
            f"📊 <b>[S&P 500 OE 리서치 일일 브리핑 - {today_str}]</b>\n\n"
            f"• 누적 분석 완료: <b>{total_count}개</b> 종목\n"
            f"• 기준(스코어 {min_score}점↑ & 안전마진 {min_upside}%↑) 충족 종목이 아직 없습니다."
        )
        ok, detail = send_telegram_message(msg)
        print(detail)
        return

    lines = [
        f"🚀 <b>[S&P 500 저평가 1티어 리포트 - {today_str}]</b>",
        f"누적 DB: <b>{total_count}개</b> | 필터: 스코어 {min_score}↑ · 안전마진 {min_upside}%↑\n",
    ]

    for idx, r in enumerate(rows, 1):
        lines.append(
            f"<b>{idx}. {r.company} ({r.ticker})</b> [{r.opinion}]\n"
            f"   • 현재가: <code>${r.close_price:.2f}</code> → 목표가: <code>${r.base_target:.2f}</code> (<b>+{r.upside_pct:.1f}%</b>)\n"
            f"   • AI 스코어: <b>{r.score}점</b> | OPM: {r.gaap_opm:.1f}% | FCF수익률: {r.fcf_yield:.1f}%\n"
        )

    ok, detail = send_telegram_message("\n".join(lines))
    print(detail)


if __name__ == "__main__":
    notify_top_undervalued_stocks()
    
def send_telegram_pdf(
    pdf_bytes: bytes,
    filename: str,
    caption: str = "",
    bot_token: str = "",
    chat_id: str = "",
) -> tuple[bool, str]:
    """생성된 PDF 바이트를 텔레그램 채팅방으로 문서(Document) 첨부 발송합니다."""
    import requests
    import os

    token = (bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    cid = (chat_id or os.getenv("TELEGRAM_CHAT_ID", "")).strip()

    if not token or not cid:
        return False, "TELEGRAM_BOT_TOKEN 또는 TELEGRAM_CHAT_ID가 설정되지 않았습니다."

    url = f"https://api.telegram.org/bot{token}/sendDocument"
    files = {"document": (filename, pdf_bytes, "application/pdf")}
    data = {"chat_id": cid, "caption": caption}

    try:
        resp = requests.post(url, data=data, files=files, timeout=20)
        if resp.status_code == 200:
            return True, "발송 성공"
        return False, f"HTTP {resp.status_code}: {resp.text}"
    except Exception as e:
        return False, str(e)