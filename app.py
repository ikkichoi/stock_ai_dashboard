import os
import pandas as pd
import streamlit as st
import plotly.express as px
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from notifier import notify_top_undervalued_stocks

# 1. 환경 변수 및 페이지 기본 설정
load_dotenv()
st.set_page_config(
    page_title="S&P 500 OE DCF AI 리서치 터미널",
    page_icon="📈",
    layout="wide"
)

# 2. Supabase DB 연결 및 전체 종목 데이터 로드
@st.cache_data(ttl=300)
def load_research_data() -> pd.DataFrame:
    db_url = os.getenv("DATABASE_URL") or st.secrets.get("DATABASE_URL", "")
    if not db_url:
        return pd.DataFrame()
    try:
        engine = create_engine(db_url)
        query = text("SELECT * FROM stock_research ORDER BY score DESC, upside_pct DESC")
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
        return df
    except Exception as e:
        st.error(f"데이터베이스 연결 오류: {e}")
        return pd.DataFrame()

df = load_research_data()

# 3. 사이드바 제어판
st.sidebar.title("⚙️ 500+ 리서치 엔진 제어")
if st.sidebar.button("🔄 최신 DB 데이터 새로고침", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("📲 텔레그램 알림 센터")
tg_min_score = st.sidebar.number_input("알림 최소 AI 스코어", min_value=50, max_value=95, value=80, step=5)
tg_min_upside = st.sidebar.number_input("알림 최소 안전마진(%)", min_value=0.0, max_value=100.0, value=15.0, step=5.0)

if st.sidebar.button("🚀 현재 조건으로 텔레그램 리포트 발송", use_container_width=True):
    with st.spinner("텔레그램으로 저평가 리포트 전송 중..."):
        notify_top_undervalued_stocks(min_score=int(tg_min_score), min_upside=float(tg_min_upside))
        st.sidebar.success("✅ 텔레그램 발송 완료! 스마트폰을 확인하세요.")

# 4. 메인 헤더
st.title("📈 S&P 500 Owner's Earnings AI 리서치 터미널")
total_cnt = len(df) if not df.empty else 0
st.caption(f"현재 커버리지: 총 {total_cnt}개 종목 분석 완료 | SEC XBRL TTM 실공시 기반 · SBC 차감 OE DCF · 자동 스케줄링 연동")

if df.empty:
    st.warning("⚠️ 현재 불러올 수 있는 종목 데이터가 없습니다. `DATABASE_URL` 설정 또는 DB 테이블명(`stock_research`)을 확인해 주세요.")
    st.stop()

# 5. 메인 3개 탭 구성
tab1, tab2, tab3 = st.tabs([
    "📑 종목별 OE DCF · 재무 정상화 리포트",
    "🏆 500+ 저평가 종목 발굴 & 랭킹",
    "🎯 섹터 매트릭스 & 내 포트폴리오 시뮬레이터"
])

# ==========================================
# [TAB 1] 개별 종목 심층 조회 리포트
# ==========================================
with tab1:
    st.subheader("🔍 개별 종목 심층 밸류에이션 조회")
    ticker_options = sorted(df["ticker"].dropna().unique().tolist())
    default_idx = ticker_options.index("NFLX") if "NFLX" in ticker_options else 0

    selected_ticker = st.selectbox(
        "조회할 종목 티커를 선택하거나 검색하세요:",
        options=ticker_options,
        index=default_idx
    )

    row = df[df["ticker"] == selected_ticker].iloc[0]

    st.markdown(f"### {row.get('company', selected_ticker)} (`{selected_ticker}`) — **{row.get('opinion', 'N/A')}**")
    st.caption(f"섹터: {row.get('sector', 'N/A')} | 시가총액: {row.get('market_cap', 'N/A')}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("현재 주가", f"${float(row.get('close_price', 0)):,.2f}")
    m2.metric("Base 목표주가", f"${float(row.get('base_target', 0)):,.2f}", delta=f"{float(row.get('upside_pct', 0)):+.2f}%")
    m3.metric("AI 애널리스트 스코어", f"{int(row.get('score', 0))}점 / 100점")
    m4.metric("GAAP OPM / FCF Yield", f"{float(row.get('gaap_opm', 0)):.1f}% / {float(row.get('fcf_yield', 0)):.1f}%")

    st.markdown("---")
    detail_cols = [c for c in df.columns if c not in ["id", "created_at", "updated_at"]]
    st.dataframe(pd.DataFrame([row[detail_cols]]), use_container_width=True, hide_index=True)

# ==========================================
# [TAB 2] 500+ 유니버스 저평가 종목 랭킹
# ==========================================
with tab2:
    st.subheader("🏆 500+ 유니버스 최신 AI 애널리스트 스코어 & 안전마진 랭킹")

    f1, f2, f3 = st.columns([1, 1, 1])
    with f1:
        min_score_filter = st.slider("최소 AI 스코어 필터", 0, 100, 0, step=5)
    with f2:
        min_upside_filter = st.slider("최소 Base 안전마진(%) 필터", -50, 100, -50, step=5)
    with f3:
        sectors = ["전체 (All Sectors)"] + sorted(df["sector"].dropna().unique().tolist())
        selected_sector = st.selectbox("GICS 섹터 필터", sectors)

    filtered_df = df[
        (df["score"] >= min_score_filter) &
        (df["upside_pct"] >= min_upside_filter)
    ].copy()

    if selected_sector != "전체 (All Sectors)":
        filtered_df = filtered_df[filtered_df["sector"] == selected_sector]

    c_info, c_btn = st.columns([3, 1])
    c_info.markdown(f"**필터링된 종목 수: {len(filtered_df)}개 / 전체 학습 완료: {len(df)}개**")
    csv_data = filtered_df.to_csv(index=False).encode("utf-8-sig")
    c_btn.download_button(
        label="📥 CSV 리포트 다운로드",
        data=csv_data,
        file_name="sp500_oe_valuation_ranking.csv",
        mime="text/csv",
        use_container_width=True
    )

    rank_cols = [
        c for c in ["company", "ticker", "sector", "market_cap", "close_price", "base_target", "upside_pct", "score", "opinion", "gaap_opm", "fcf_yield"]
        if c in filtered_df.columns
    ]
    st.dataframe(filtered_df[rank_cols], use_container_width=True, hide_index=True)

# ==========================================
# [TAB 3] 섹터 4사분면 매트릭스 & 포트폴리오 시뮬레이터
# ==========================================
with tab3:
    st.subheader("🎯 수익성(OPM) vs 안전마진(Upside) 4사분면 매트릭스")
    st.caption("우측 상단(고수익성 + 높은 안전마진)에 위치한 종목일수록 펀더멘털 대비 저평가 매력이 높습니다.")

    chart_df = df[(df["gaap_opm"].between(-20, 90)) & (df["upside_pct"].between(-50, 150))].copy()

    fig = px.scatter(
        chart_df,
        x="gaap_opm",
        y="upside_pct",
        color="sector",
        size="score",
        hover_name="company",
        hover_data={
            "ticker": True,
            "close_price": ":.2f",
            "base_target": ":.2f",
            "upside_pct": ":.1f",
            "gaap_opm": ":.1f",
            "fcf_yield": ":.1f",
            "score": True
        },
        labels={
            "gaap_opm": "GAAP 영업이익률 (OPM %)",
            "upside_pct": "Base 목표가 대비 안전마진 (%)",
            "sector": "GICS 섹터",
            "score": "AI 스코어"
        },
        height=550
    )
    fig.add_hline(y=15, line_dash="dash", line_color="green", annotation_text="목표 안전마진 (+15%)")
    fig.add_vline(x=20, line_dash="dash", line_color="gray", annotation_text="우량 OPM (20%)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("💼 내 관심종목(Watchlist) 기대수익률 & 최적 비중 시뮬레이터")

    available_tickers = sorted(df["ticker"].dropna().unique().tolist())
    default_tickers = [t for t in ["GOOGL", "NFLX", "APP", "TMUS"] if t in available_tickers]
    if not default_tickers and available_tickers:
        default_tickers = available_tickers[:3]

    selected_watchlist = st.multiselect(
        "분석할 관심종목 티커를 선택하세요:",
        options=available_tickers,
        default=default_tickers
    )

    if selected_watchlist:
        watch_df = df[df["ticker"].isin(selected_watchlist)][
            [c for c in ["ticker", "company", "sector", "close_price", "base_target", "upside_pct", "score", "opinion"] if c in df.columns]
        ].copy()

        avg_upside = watch_df["upside_pct"].mean()
        avg_score = watch_df["score"].mean()

        c1, c2, c3 = st.columns(3)
        c1.metric("선택 종목 수", f"{len(watch_df)}개")
        c2.metric("동일비중 평균 기대수익률", f"+{avg_upside:.2f}%")
        c3.metric("포트폴리오 평균 AI 스코어", f"{avg_score:.1f}점")

        st.dataframe(watch_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        st.subheader("⚖️ AI 스코어 · 안전마진 가중 최적 비중 배분 (Position Sizing)")
        total_capital = st.number_input(
            "총 투자 예정 금액 (USD $):",
            min_value=1000,
            max_value=10000000,
            value=10000,
            step=1000
        )

        alloc_df = watch_df.copy()
        alloc_df["raw_weight"] = ((alloc_df["score"] / 100.0) ** 2) * alloc_df["upside_pct"].clip(lower=1.0)
        total_weight = alloc_df["raw_weight"].sum()

        alloc_df["추천비중(%)"] = (alloc_df["raw_weight"] / total_weight * 100).round(2)
        alloc_df["배분금액($)"] = (total_capital * alloc_df["추천비중(%)"] / 100).round(2)
        alloc_df["예상수익금($)"] = (alloc_df["배분금액($)"] * (alloc_df["upside_pct"] / 100)).round(2)

        weighted_upside = (alloc_df["upside_pct"] * (alloc_df["추천비중(%)"] / 100)).sum()
        total_expected_profit = alloc_df["예상수익금($)"].sum()

        m1, m2 = st.columns(2)
        m1.metric("가중 배분 적용 기대수익률", f"+{weighted_upside:.2f}%", delta=f"동일비중 대비 +{weighted_upside - avg_upside:.2f}%p")
        m2.metric("목표가 도달 시 총 예상 수익금", f"${total_expected_profit:,.2f}")

        display_cols = ["ticker", "company", "score", "upside_pct", "추천비중(%)", "배분금액($)", "예상수익금($)"]
        st.dataframe(
            alloc_df[display_cols].sort_values(by="추천비중(%)", ascending=False),
            use_container_width=True,
            hide_index=True
        )