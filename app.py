import plotly.express as px
from notifier import notify_top_undervalued_stocks

# --- [사이드바 추가] 텔레그램 리포트 즉시 발송 컨트롤 ---
st.sidebar.markdown("---")
st.sidebar.subheader("📲 텔레그램 알림 센터")
tg_min_score = st.sidebar.number_input("알림 최소 AI 스코어", min_value=50, max_value=95, value=80, step=5)
tg_min_upside = st.sidebar.number_input("알림 최소 안전마진(%)", min_value=0.0, max_value=100.0, value=15.0, step=5.0)

if st.sidebar.button("🚀 현재 조건으로 텔레그램 리포트 발송", use_container_width=True):
    with st.spinner("텔레그램으로 저평가 리포트 전송 중..."):
        notify_top_undervalued_stocks(min_score=int(tg_min_score), min_upside=float(tg_min_upside))
        st.sidebar.success("✅ 텔레그램 발송 요청 완료! 스마트폰을 확인하세요.")

# --- [메인 화면] 3개 탭 구조로 고도화 ---
tab1, tab2, tab3 = st.tabs([
    "📑 종목별 OE DCF · 재무 정상화 리포트",
    "🏆 500+ 저평가 종목 발굴 & 랭킹",
    "🎯 섹터 매트릭스 & 내 포트폴리오 시뮬레이터"
])

# (기존 tab1, tab2 코드는 그대로 유지)

# --- [신규 Tab 3] 섹터 4사분면 매트릭스 & 포트폴리오 시뮬레이터 ---
with tab3:
    st.subheader("🎯 수익성(OPM) vs 안전마진(Upside) 4사분면 매트릭스")
    st.caption("우측 상단(고수익성 + 높은 안전마진)에 위치한 종목일수록 펀더멘털 대비 저평가 매력이 높습니다.")

    if not df.empty:
        # 극단치(이상치) 시각 왜곡 방지를 위한 필터링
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
        # 기준선 (안전마진 15%, 영업이익률 20%) 표시
        fig.add_hline(y=15, line_dash="dash", line_color="green", annotation_text="목표 안전마진 (+15%)")
        fig.add_vline(x=20, line_dash="dash", line_color="gray", annotation_text="우량 OPM (20%)")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("💼 내 관심종목(Watchlist) 기대수익률 시뮬레이터")
        default_tickers = ["GOOGL", "NFLX", "APP", "TMUS"]
        available_tickers = sorted(df["ticker"].dropna().unique().tolist())
        valid_defaults = [t for t in default_tickers if t in available_tickers]

        selected_watchlist = st.multiselect(
            "분석할 관심종목 티커를 선택하세요 (동일 비중 투자 가정):",
            options=available_tickers,
            default=valid_defaults
        )

        if selected_watchlist:
            watch_df = df[df["ticker"].isin(selected_watchlist)][
                ["ticker", "company", "sector", "close_price", "base_target", "upside_pct", "score", "opinion"]
            ].copy()

            avg_upside = watch_df["upside_pct"].mean()
            avg_score = watch_df["score"].mean()

            c1, c2, c3 = st.columns(3)
            c1.metric("선택 종목 수", f"{len(watch_df)}개")
            c2.metric("포트폴리오 평균 기대수익률", f"+{avg_upside:.2f}%")
            c3.metric("포트폴리오 평균 AI 스코어", f"{avg_score:.1f}점")

            st.dataframe(watch_df, use_container_width=True, hide_index=True)
            if selected_watchlist:
            st.markdown("---")
            st.subheader("⚖️ AI 스코어 · 안전마진 가중 최적 비중 배분 (Position Sizing)")
            total_capital = st.number_input(
                "총 투자 예정 금액 (USD $):",
                min_value=1000,
                max_value=10000000,
                value=10000,
                step=1000
            )

            # 가중치 공식: (AI 스코어 / 100)^2 * 양수 안전마진(최소 1% 보정)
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