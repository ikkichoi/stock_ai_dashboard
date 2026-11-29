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


def send_telegram_message(message: str, bot_token: str = None, chat_id: str = None) -> bool:
    token = bot_token or TELEGRAM_BOT_TOKEN
    cid = chat_id or TELEGRAM_CHAT_ID
    if not token or not cid:
        print("⚠️ TELEGRAM_BOT_TOKEN 또는 TELEGRAM_CHAT_ID가 설정되지 않았습니다.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": cid,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        print("✅ 텔레그램 리포트 전송 완료!")
        return True
    except Exception as e:
        print(f"❌ 텔레그램 전송 실패: {e}")
        return False


def notify_from_dataframe(df, min_score: int = 80, min_upside: float = 15.0, bot_token: str = None, chat_id: str = None) -> bool:
    """Streamlit 대시보드에서 이미 불러온 DataFrame으로 즉시 텔레그램 리포트 발송"""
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
        send_telegram_message(msg)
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

    send_telegram_message("\n".join(lines))


if __name__ == "__main__":
    notify_top_undervalued_stocks()