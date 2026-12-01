from backtester import run_portfolio_backtest
import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from database import init_db, load_history, load_latest_snapshot
from collector import get_target_universe, sync_sp500_universe, run_ai_pipeline_once
from notifier import notify_from_dataframe

init_db()
st.set_page_config(page_title="AI 주식 500+ Owner's Earnings 리서치", page_icon="🤖", layout="wide")

universe_df = get_target_universe()

st.title("🤖 AI 주식 500+ Owner's Earnings 펀더멘털 리서치")
st.caption(
    f"현재 커버리지: 총 **{len(universe_df)}개 종목** (S&P 500 + 주요 플랫폼/반도체) | "
    "SBC 차감 Owner's Earnings DCF · GAAP OPM 분리 · Bear/Base/Bull 시나리오 자동 산출"
)

# ================= 사이드바 파이프라인 제어 =================
with st.sidebar:
    st.header("⚙️ 500+ 리서치 엔진 제어")

    if st.button("🌐 S&P 500 유니버스 동기화 (500+)", use_container_width=True):
        with st.spinner("S&P 500 구성종목(500+) 동기화 중..."):
            try:
                universe_df = sync_sp500_universe()
                st.success(f"총 {len(universe_df)}개 종목 동기화 완료!")
                st.rerun()
            except Exception as e:
                st.exception(e)

    st.divider()
    st.subheader("🚀 배치 AI 리서치 실행")
    sectors = ["전체 (All Sectors)"] + sorted(universe_df["sector"].dropna().unique().tolist())
    selected_sector = st.selectbox("대상 섹터 필터 (GICS 기준)", sectors)
    batch_limit = st.slider("1회 실행 종목 수 (API 안전 배치)", min_value=1, max_value=100, value=10)

    if st.button("▶️ 선택 섹터 AI 분석 실행", type="primary", use_container_width=True):
        prog_bar = st.progress(0)
        status_txt = st.empty()

        def update_prog(curr, tot, msg):
            prog_bar.progress(curr / tot if tot > 0 else 1.0)
            status_txt.text(msg)

        try:
            count = run_ai_pipeline_once(
                limit=batch_limit,
                target_sector=selected_sector,
                progress_callback=update_prog,
            )
            if count == 0:
                st.warning("분석 대상 종목을 찾지 못했습니다. 먼저 'S&P 500 유니버스 동기화'를 실행하세요.")
            else:
                st.success(f"{count}개 종목 리서치 완료!")
                st.rerun()
        except Exception as e:
            st.error(f"실행 오류: {e}")

    st.divider()
    st.subheader("🔍 개별 종목 심층 조회 & 즉시 분석")
    company_options = universe_df["company"].tolist()
    default_idx = company_options.index("Netflix") if "Netflix" in company_options else 0
    selected_company = st.selectbox("종목 선택 (검색 가능)", company_options, index=default_idx)

    target_row = universe_df[universe_df["company"] == selected_company].iloc[0]
    target_ticker = target_row["ticker"]
    target_sector_label = target_row["sector"]

    if st.button(f"⚡ '{selected_company}' 즉시 심층 분석", use_container_width=True):
        st.write(f"1️⃣ 버튼 클릭됨: {selected_company} ({target_ticker})")
        try:
            cnt = run_ai_pipeline_once(limit=1, specific_tickers=[target_ticker])
            st.write(f"2️⃣ 실행 완료 반환값: {cnt}")
            if cnt == 0:
                st.error("⚠️ 반환값이 0입니다. 유니버스 매칭 실패 또는 API 호출 중단!")
            else:
                st.success("✅ DB 저장 성공! 새로고침합니다.")
                st.rerun()
        except Exception as e:
            st.exception(e)

    # 📲 사이드바 텔레그램 알림 센터 (with st.sidebar 블록 내부에 깔끔히 배치)
    st.divider()
    st.subheader("📲 텔레그램 알림 센터")
    tg_min_score = st.number_input("알림 최소 AI 스코어", min_value=50, max_value=95, value=80, step=5)
    tg_min_upside = st.number_input("알림 최소 안전마진(%)", min_value=0.0, max_value=100.0, value=15.0, step=5.0)

    if st.button("🚀 현재 조건으로 텔레그램 리포트 발송", use_container_width=True):
        with st.spinner("텔레그램으로 저평가 리포트 전송 중..."):
            snap_df_tg = load_latest_snapshot()
            raw_token = os.getenv("TELEGRAM_BOT_TOKEN") or st.secrets.get("TELEGRAM_BOT_TOKEN", "")
            raw_cid = os.getenv("TELEGRAM_CHAT_ID") or st.secrets.get("TELEGRAM_CHAT_ID", "")
            tg_token = str(raw_token).strip().strip('"').strip("'")
            tg_chat_id = str(raw_cid).strip().strip('"').strip("'")

            ok, detail_msg = notify_from_dataframe(
                snap_df_tg,
                min_score=int(tg_min_score),
                min_upside=float(tg_min_upside),
                bot_token=tg_token,
                chat_id=tg_chat_id
            )
            if ok:
                st.success("✅ 텔레그램 발송 완료! 스마트폰을 확인하세요.")
            else:
                st.error(f"❌ 실패 원인: {detail_msg}")

# ================= 메인 탭 구성 =================
tab1, tab2, tab3 = st.tabs([
    "📑 종목별 OE DCF · 재무 정상화 리포트",
    "🏆 500+ 저평가 종목 발굴 & 랭킹",
    "🎯 섹터 매트릭스 & 내 포트폴리오 비중 시뮬레이터"
])

with tab1:
    history_df = load_history(selected_company)

    if history_df.empty:
        st.info(
            f"💡 **[{selected_company} ({target_ticker}) | GICS: {target_sector_label}]**의 분석 기록이 아직 없습니다.\n\n"
            f"왼쪽 사이드바에서 **'⚡ {selected_company} 즉시 심층 분석'** 버튼을 누르시면 SBC 차감 Owner's Earnings와 목표주가가 즉시 산출됩니다."
        )
    else:
        latest = history_df.iloc[0]
        st.subheader(f"📌 {selected_company} ({latest['ticker']}) — GICS: {latest['sector']}")

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("최근 종가", f"{latest['close_price']:,.2f}")
        c2.metric("AI 투자 스코어", f"{latest['score']} / 100")
        c3.metric("투자의견", latest["opinion"])
        upside = latest.get("upside_pct")
        c4.metric("Base 안전마진(괴리율)", f"{upside:+.1f}%" if pd.notna(upside) else "N/A")
        c5.metric("업데이트 시각", str(latest["updated_at"])[:16])

        st.markdown("#### 📐 재무 팩트 & Owner's Earnings (SBC 차감)")
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("시가총액", latest.get("market_cap") or "N/A")
        m2.metric("GAAP OPM", f"{latest['gaap_opm']:.1f}%" if pd.notna(latest.get("gaap_opm")) else "N/A")
        m3.metric("FCF Yield", f"{latest['fcf_yield']:.1f}%" if pd.notna(latest.get("fcf_yield")) else "N/A")
        m4.metric("OE Yield (FCF-SBC)", f"{latest['oe_yield']:.1f}%" if pd.notna(latest.get("oe_yield")) else "N/A")
        m5.metric("EV/EBITDA", f"{latest['ev_ebitda']:.1f}x" if pd.notna(latest.get("ev_ebitda")) else "N/A")
        m6.metric("순부채/EBITDA", f"{latest['net_debt_ebitda']:.2f}x" if pd.notna(latest.get("net_debt_ebitda")) else "N/A")

        st.markdown("#### 🎯 12개월 적정주가 시나리오 (Bear / Base / Bull)")
        t1, t2, t3 = st.columns(3)
        t1.metric("🐻 Bear 시나리오", f"{latest['bear_target']:,.2f}" if pd.notna(latest.get("bear_target")) else "N/A")
        t2.metric("🎯 Base 기본가치", f"{latest['base_target']:,.2f}" if pd.notna(latest.get("base_target")) else "N/A")
        t3.metric("🐂 Bull 시나리오", f"{latest['bull_target']:,.2f}" if pd.notna(latest.get("bull_target")) else "N/A")

        with st.container(border=True):
            st.markdown(f"**⚖️ 주 평가법 & 멀티플:** `{latest.get('valuation_metric', 'N/A')}`")
            if latest.get("dcf_assumptions"):
                st.markdown(f"**📊 시나리오 가정 (성장/할인율/g 또는 배수):** `{latest['dcf_assumptions']}`")
            if latest.get("normalization_note"):
                st.warning(f"**⚠️ 회계·자본구조 정상화 주의:** {latest['normalization_note']}")
            st.markdown(f"**💡 핵심 결론:** {latest['summary']}")
            st.markdown("**🧠 7단계 기관 리서치 산출 근거:**")
            st.write(latest.get("reasoning") or "상세 근거가 기록되지 않았습니다.")

        chart_df = history_df.sort_values("id")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=chart_df["updated_at"], y=chart_df["close_price"], name="종가", mode="lines+markers")
        )
        fig.add_trace(
            go.Scatter(
                x=chart_df["updated_at"],
                y=chart_df["score"],
                name="AI 스코어",
                yaxis="y2",
                mode="lines+markers",
                line=dict(dash="dot"),
            )
        )
        fig.update_layout(
            title="누적 주가 vs AI 스코어 추이",
            yaxis=dict(title="주가"),
            yaxis2=dict(title="AI 스코어", overlaying="y", side="right", range=[0, 100]),
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("🏆 500+ 유니버스 최신 AI 애널리스트 스코어 & 안전마진 랭킹")
    snap_df = load_latest_snapshot()

    if snap_df.empty:
        st.warning("아직 학습·분석된 종목 데이터가 없습니다. 왼쪽 사이드바에서 AI 분석을 실행해 주세요.")
    else:
        fc1, fc2, fc3 = st.columns([2, 2, 1])
        min_score = fc1.slider("최소 AI 스코어 필터", 0, 100, 0)
        min_upside = fc2.slider("최소 Base 안전마진(%) 필터", -50, 100, -50)

        filtered_df = snap_df[
            (snap_df["score"] >= min_score)
            & (snap_df["upside_pct"].fillna(-999) >= min_upside)
        ].copy()

        csv_bytes = filtered_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        fc3.markdown("<br>", unsafe_allow_html=True)
        fc3.download_button(
            label="📥 CSV 리포트 다운로드",
            data=csv_bytes,
            file_name="ai_sp500_oe_research_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.write(f"필터링된 종목 수: **{len(filtered_df)}개** / 전체 학습 완료: **{len(snap_df)}개**")
        show_cols = [
            "company", "ticker", "sector", "market_cap", "close_price",
            "base_target", "upside_pct", "score", "opinion",
            "gaap_opm", "fcf_yield", "oe_yield", "ev_ebitda", "net_debt_ebitda",
            "valuation_metric", "normalization_note",
        ]
        existing_show_cols = [c for c in show_cols if c in filtered_df.columns]
        st.dataframe(filtered_df[existing_show_cols], use_container_width=True, hide_index=True)

with tab3:
    st.markdown("---")
    st.subheader("💼 내 실제 계좌 리밸런싱 & 비중 자동 조정 시뮬레이터")
    st.caption("현재 보유 수량과 평단가를 표에 직접 입력하면, AI 스코어·안전마진 기반 목표 비중 달성을 위한 매수/매도 주수를 계산합니다.")

    df = load_latest_snapshot()
    # 전체 유니버스(500+)에서 티커 선택 가능하도록 변경
    all_universe_tickers = sorted(universe_df["ticker"].dropna().unique().tolist())
    analyzed_tickers = set(df["ticker"].dropna().unique().tolist()) if not df.empty else set()

    default_tickers = [t for t in ["GOOGL", "NFLX", "APP", "TMUS"] if t in all_universe_tickers]
    if not default_tickers and all_universe_tickers:
        default_tickers = all_universe_tickers[:3]

    selected_watchlist = st.multiselect(
        "보유 중이거나 편입할 종목 티커를 선택하세요 (S&P 500 전체 선택 가능):",
        options=all_universe_tickers,
        default=default_tickers
    )

    if selected_watchlist:
        # 아직 AI 분석이 안 된 종목이 있는지 체크
        missing_tickers = [t for t in selected_watchlist if t not in analyzed_tickers]

        if missing_tickers:
            st.warning(f"⚠️ 선택한 종목 중 아직 AI 적정가 분석이 안 된 종목이 있습니다: **{', '.join(missing_tickers)}**")
            if st.button(f"⚡ 미분석 {len(missing_tickers)}개 종목 즉시 AI 분석 실행하기", type="primary"):
                with st.spinner(f"{', '.join(missing_tickers)} AI 분석 진행 중..."):
                    run_ai_pipeline_once(limit=len(missing_tickers), specific_tickers=missing_tickers)
                    st.success("✅ 분석 완료! 리밸런싱 표를 불러옵니다.")
                    st.rerun()

        # 이미 분석 완료된 종목들로 리밸런싱 시뮬레이터 표시
        ready_tickers = [t for t in selected_watchlist if t in analyzed_tickers]
        if ready_tickers:
            base_watch = df[df["ticker"].isin(ready_tickers)][
                [c for c in ["ticker", "company", "close_price", "base_target", "upside_pct", "score", "sector", "gaap_opm", "oe_yield", "net_debt_ebitda"] if c in df.columns]
            ].copy()

            input_df = pd.DataFrame({
                "티커": base_watch["ticker"].values,
                "종목명": base_watch["company"].values,
                "현재가($)": base_watch["close_price"].astype(float).round(2).values,
                "보유수량(주)": [10] * len(base_watch),
                "내_평단가($)": base_watch["close_price"].astype(float).round(2).values,
            })

            edited_df = st.data_editor(
                input_df,
                column_config={
                    "티커": st.column_config.TextColumn(disabled=True),
                    "종목명": st.column_config.TextColumn(disabled=True),
                    "현재가($)": st.column_config.NumberColumn(disabled=True, format="$%.2f"),
                    "보유수량(주)": st.column_config.NumberColumn(min_value=0, step=1, format="%d주"),
                    "내_평단가($)": st.column_config.NumberColumn(min_value=0.0, step=0.5, format="$%.2f"),
                },
                use_container_width=True,
                hide_index=True
            )

            extra_cash = st.number_input(
                "추가 투입할 현금 (USD $, 기존 보유분만으로 비중 조절 시 0 입력):",
                min_value=0,
                max_value=10000000,
                value=2000,
                step=500
            )

            reb_df = pd.merge(
                edited_df,
                base_watch[["ticker", "base_target", "upside_pct", "score","sector", "gaap_opm", "oe_yield", "net_debt_ebitda"]],
                left_on="티커",
                right_on="ticker"
            )

            reb_df["현재평가액($)"] = (reb_df["현재가($)"] * reb_df["보유수량(주)"]).round(2)
            reb_df["현재수익률(%)"] = reb_df.apply(
                lambda r: ((r["현재가($)"] - r["내_평단가($)"]) / r["내_평단가($)"] * 100) if r["내_평단가($)"] > 0 and r["보유수량(주)"] > 0 else 0.0,
                axis=1
            ).round(2)

            total_stock_value = reb_df["현재평가액($)"].sum()
            total_portfolio_value = total_stock_value + extra_cash

            if ready_tickers:
            # 1) base_watch와 pd.merge에 sector, gaap_opm, oe_yield, net_debt_ebitda 포함
            needed_cols = ["ticker", "company", "sector", "close_price", "base_target", "upside_pct", "score", "gaap_opm", "oe_yield", "net_debt_ebitda"]
            base_watch = df[df["ticker"].isin(ready_tickers)][
                [c for c in needed_cols if c in df.columns]
            ].copy()

            input_df = pd.DataFrame({
                "티커": base_watch["ticker"].values,
                "종목명": base_watch["company"].values,
                "현재가($)": base_watch["close_price"].astype(float).round(2).values,
                "보유수량(주)": [10] * len(base_watch),
                "내_평단가($)": base_watch["close_price"].astype(float).round(2).values,
            })

            edited_df = st.data_editor(
                input_df,
                column_config={
                    "티커": st.column_config.TextColumn(disabled=True),
                    "종목명": st.column_config.TextColumn(disabled=True),
                    "현재가($)": st.column_config.NumberColumn(disabled=True, format="$%.2f"),
                    "보유수량(주)": st.column_config.NumberColumn(min_value=0, step=1, format="%d주"),
                    "내_평단가($)": st.column_config.NumberColumn(min_value=0.0, step=0.5, format="$%.2f"),
                },
                use_container_width=True,
                hide_index=True
            )

            extra_cash = st.number_input(
                "추가 투입할 현금 (USD $, 기존 보유분만으로 비중 조절 시 0 입력):",
                min_value=0, max_value=10000000, value=2000, step=500
            )

            merge_cols = [c for c in ["ticker", "sector", "base_target", "upside_pct", "score", "gaap_opm", "oe_yield", "net_debt_ebitda"] if c in base_watch.columns]
            reb_df = pd.merge(edited_df, base_watch[merge_cols], left_on="티커", right_on="ticker")

            reb_df["현재평가액($)"] = (reb_df["현재가($)"] * reb_df["보유수량(주)"]).round(2)
            reb_df["현재수익률(%)"] = reb_df.apply(
                lambda r: ((r["현재가($)"] - r["내_평단가($)"]) / r["내_평단가($)"] * 100) if r["내_평단가($)"] > 0 and r["보유수량(주)"] > 0 else 0.0,
                axis=1
            ).round(2)

            total_stock_value = reb_df["현재평가액($)"].sum()
            total_portfolio_value = total_stock_value + extra_cash

            reb_df["현재비중(%)"] = (
                (reb_df["현재평가액($)"] / total_stock_value * 100).round(2) if total_stock_value > 0 else 0.0
            )

            # ✅ [여기가 새로 추가된 ETF 비율 + 10년 지속가능 ROE(퀄리티) 슬라이더 계산부!]
            has_etf = (reb_df["sector"] == "Index / ETF").any() if "sector" in reb_df.columns else False
            has_stock = (reb_df["sector"] != "Index / ETF").any() if "sector" in reb_df.columns else True

            col_s1, col_s2 = st.columns(2)
            if has_etf and has_stock:
                etf_target_ratio = col_s1.slider("🛡️ 코어(지수 ETF) 목표 비중 (%):", 0, 100, 50, 5)
            elif has_etf:
                etf_target_ratio = 100
            else:
                etf_target_ratio = 0

            quality_tilt = col_s2.slider(
                "💎 개별주 성향 (0=안전마진 중심 ↔ 100=10년 지속ROE·퀄리티 중심):",
                0, 100, 60, 10
            ) if has_stock else 50

            stock_target_ratio = 100 - etf_target_ratio
            is_etf = (reb_df["sector"] == "Index / ETF") if "sector" in reb_df.columns else pd.Series([False] * len(reb_df))
            reb_df["AI목표비중(%)"] = 0.0
            reb_df["추정지속ROE(%)"] = 0.0

            if is_etf.any() and etf_target_ratio > 0:
                reb_df.loc[is_etf, "AI목표비중(%)"] = round(etf_target_ratio / is_etf.sum(), 2)

            if (~is_etf).any() and stock_target_ratio > 0:
                sub = reb_df.loc[~is_etf].copy()
                opm_part = sub["gaap_opm"].fillna(15.0).clip(lower=0.0, upper=50.0) * 0.65 if "gaap_opm" in sub.columns else 10.0
                oe_part = sub["oe_yield"].fillna(4.0).clip(lower=0.0, upper=15.0) * 1.2 if "oe_yield" in sub.columns else 5.0
                est_roe = (opm_part + oe_part).clip(upper=35.0)

                if "net_debt_ebitda" in sub.columns:
                    est_roe = est_roe.where(~(sub["net_debt_ebitda"].fillna(0) > 2.5), est_roe * 0.8)

                val_score = sub["upside_pct"].clip(lower=2.0)
                qual_score = est_roe * ((sub["score"] / 100.0) ** 2) * 1.5
                w_q = quality_tilt / 100.0
                hybrid_w = ((sub["score"] / 100.0) ** 1.5) * ((1 - w_q) * val_score + w_q * qual_score)

                reb_df.loc[~is_etf, "추정지속ROE(%)"] = est_roe.round(1)
                reb_df.loc[~is_etf, "AI목표비중(%)"] = (hybrid_w / hybrid_w.sum() * stock_target_ratio).round(2)
            # ✅ [여기까지]

            reb_df["목표평가액($)"] = (total_portfolio_value * reb_df["AI목표비중(%)"] / 100).round(2)            reb_df["조정금액($)"] = (reb_df["목표평가액($)"] - reb_df["현재평가액($)"]).round(2)
            reb_df["주문수량(주)"] = reb_df.apply(
                lambda r: round(r["조정금액($)"] / r["현재가($)"], 1) if r["현재가($)"] > 0 else 0.0,
                axis=1
            )

            total_cost = (reb_df["내_평단가($)"] * reb_df["보유수량(주)"]).sum()
            current_pnl = total_stock_value - total_cost
            weighted_upside = (reb_df["upside_pct"] * (reb_df["AI목표비중(%)"] / 100)).sum()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("기존 주식 평가액", f"${total_stock_value:,.2f}", delta=f"평가손익 ${current_pnl:+,.2f}")
            c2.metric("리밸런싱 총 운용자산", f"${total_portfolio_value:,.2f}")
            c3.metric("리밸런싱 후 기대수익률", f"+{weighted_upside:.2f}%")
            c4.metric("목표가 도달 시 예상 수익", f"${(total_portfolio_value * weighted_upside / 100):,.2f}")

            result_cols = [
                "티커", "현재평가액($)", "현재수익률(%)", "현재비중(%)",
                "AI목표비중(%)", "조정금액($)", "주문수량(주)", "score", "upside_pct"
            ]
            st.dataframe(
                reb_df[result_cols].sort_values(by="AI목표비중(%)", ascending=False),
                use_container_width=True,
                hide_index=True
            )
            st.markdown("---")
            st.subheader("📈 포트폴리오 백테스팅 & 리스크 진단 (vs S&P 500)")
            st.caption("AI 추천 목표 비중으로 과거 1년/3년간 운용했을 때의 누적 수익률 곡선, 최대낙폭(MDD), 샤프 지수 및 섹터 편중도를 진단합니다.")

            bt_col1, bt_col2 = st.columns([1, 2])
            bt_period = bt_col1.selectbox("백테스트 기간 선택", ["1y", "2y", "3y", "5y"], index=0)

            if bt_col2.button("🔍 현재 목표 비중으로 백테스트 & 리스크 진단 실행", type="primary"):
                with st.spinner("과거 주가 시계열 수집 및 리스크 지표 산출 중..."):
                    weight_map = dict(zip(reb_df["티커"], reb_df["AI목표비중(%)"] / 100.0))
                    bt_res = run_portfolio_backtest(weight_map, benchmark_ticker="VOO", period=bt_period)

                    if "error" in bt_res:
                        st.error(bt_res["error"])
                    else:
                        # 1) 핵심 리스크 성과 카드 4개
                        r1, r2, r3, r4 = st.columns(4)
                        r1.metric(
                            "연환산 수익률 (CAGR)",
                            f"{bt_res['ann_return']:+.2f}%",
                            delta=f"VOO 대비 {bt_res['alpha']:+.2f}%p"
                        )
                        r2.metric(
                            "최대낙폭 (MDD)",
                            f"{bt_res['max_drawdown']:.2f}%",
                            delta=f"VOO MDD {bt_res['bench_mdd']:.2f}%",
                            delta_color="inverse"
                        )
                        r3.metric("샤프 지수 (Sharpe)", f"{bt_res['sharpe_ratio']:.2f}")
                        r4.metric("연환산 변동성", f"{bt_res['ann_vol']:.2f}%")

                        # 2) 누적 수익률 곡선 & 섹터 편중도 차트 나란히 배치
                        chart_c1, chart_c2 = st.columns([3, 2])

                        with chart_c1:
                            curve_df = bt_res["curve_df"]
                            fig_perf = go.Figure()
                            fig_perf.add_trace(go.Scatter(
                                x=curve_df["날짜"], y=curve_df["내 추천 포트폴리오"],
                                name="내 추천 포트폴리오", line=dict(width=3, color="#2563EB")
                            ))
                            fig_perf.add_trace(go.Scatter(
                                x=curve_df["날짜"], y=curve_df["벤치마크 (VOO)"],
                                name="벤치마크 (VOO)", line=dict(width=2, dash="dash", color="#6B7280")
                            ))
                            fig_perf.update_layout(
                                title=f"누적 자산 성장 추이 (초기 자본 = 100, 기간: {bt_period})",
                                yaxis_title="자산 지수 (기준=100)",
                                hovermode="x unified",
                                height=400
                            )
                            st.plotly_chart(fig_perf, use_container_width=True)

                        with chart_c2:
                            # 섹터 편중도 도넛 차트
                            sector_alloc = reb_df.groupby("sector")["AI목표비중(%)"].sum().reset_index()
                            fig_pie = px.pie(
                                sector_alloc,
                                values="AI목표비중(%)",
                                names="sector",
                                hole=0.45,
                                title="GICS 섹터별 자산 배분 편중도"
                            )
                            fig_pie.update_layout(height=400)
                            st.plotly_chart(fig_pie, use_container_width=True)

                            # 특정 섹터 50% 초과 시 리스크 경고
                            max_sec = sector_alloc.sort_values(by="AI목표비중(%)", ascending=False).iloc[0]
                            if max_sec["sector"] != "Index / ETF" and max_sec["AI목표비중(%)"] > 50:
                                st.warning(f"⚠️ **섹터 쏠림 주의:** 개별 섹터(**{max_sec['sector']}**) 비중이 **{max_sec['AI목표비중(%)']:.1f}%**로 과도하게 집중되어 있습니다.")