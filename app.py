from notifier import notify_from_dataframe, send_telegram_pdf
from pdf_reporter import generate_investment_memo_pdf, generate_portfolio_report_pdf
from pdf_reporter import generate_investment_memo_pdf
from optimizer import load_learned_weights, run_self_learning_optimization
import os
import json
import numpy as np
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from database import (
    init_db,
    load_history,
    load_latest_snapshot,
    is_postgres,
    get_db_status,
    reset_pg_check,
    load_portfolio_holdings,
    save_portfolio_holdings,
    load_portfolio_settings,
    save_portfolio_settings,
    save_learned_formula,
    load_all_learned_formulas,
    delete_learned_formula,
)
from collector import get_target_universe, sync_sp500_universe, run_ai_pipeline_once
from notifier import notify_from_dataframe
from backtester import run_portfolio_backtest
from formula_learner import (
    FEATURE_KEYS,
    FEATURE_LABELS,
    learn_stock_formula,
    score_stock_with_learned_formula,
)

init_db()
st.set_page_config(page_title="AI 주식 500+ Owner's Earnings 리서치", page_icon="🤖", layout="wide")

universe_df = get_target_universe()

st.title("🤖 AI 주식 500+ Owner's Earnings 펀더멘털 리서치")
st.caption(
    f"현재 커버리지: 총 **{len(universe_df)}개 종목** (S&P 500 + 주요 플랫폼/반도체/ETF) | "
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

    # 📲 사이드바 텔레그램 알림 센터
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
tab1, tab2, tab3, tab4 = st.tabs([
    "📑 종목별 OE DCF · 재무 정상화 리포트",
    "🏆 500+ 저평가 종목 발굴 & 랭킹",
    "🎯 섹터 매트릭스 & 내 포트폴리오 비중 시뮬레이터",
    "🧠 공식 상관관계 학습 (과거 차트 검증)",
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
        head_c1, head_c2 = st.columns([3, 1])
        head_c1.subheader(f"📌 {selected_company} ({latest['ticker']}) — GICS: {latest['sector']}")

        pdf_bytes = generate_investment_memo_pdf(selected_company, latest)
        head_c2.download_button(
         label="📄 기관급 PDF 메모 다운로드",
         data=pdf_bytes,
         file_name=f"{latest['ticker']}_Investment_Memo.pdf",
         mime="application/pdf",
         type="primary",
         use_container_width=True,
        )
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
    st.subheader("💼 내 실제 계좌 리밸런싱 & 비중 자동 조정 시뮬레이터")
    st.caption("현재 보유 수량과 평단가를 표에 직접 입력하면, 지수 ETF 비율과 10년 지속가능 ROE·안전마진(또는 차트 상관관계 학습 공식)을 반영한 목표 비중 및 매수/매도 주수를 계산합니다.")

    df = load_latest_snapshot()
    all_universe_tickers = sorted(universe_df["ticker"].dropna().unique().tolist())
    analyzed_tickers = set(df["ticker"].dropna().unique().tolist()) if not df.empty else set()
    learned_formulas = load_all_learned_formulas()

    default_tickers = [t for t in ["VOO", "QQQ", "GOOGL", "NFLX"] if t in all_universe_tickers]
    if not default_tickers and all_universe_tickers:
        default_tickers = all_universe_tickers[:3]

    # DB에서 저장된 포트폴리오 상태 1회 로드 (새로고침/페이지 업데이트 시에도 유지)
    if "portfolio_loaded" not in st.session_state:
        saved_settings = load_portfolio_settings("default")
        saved_holdings = load_portfolio_holdings("default")
        saved_wl = [t for t in saved_settings.get("watchlist", []) if t in all_universe_tickers]
        st.session_state["saved_watchlist"] = saved_wl if saved_wl else default_tickers
        st.session_state["saved_holdings"] = saved_holdings
        st.session_state["saved_extra_cash"] = float(saved_settings.get("extra_cash", 2000.0))
        st.session_state["saved_etf_ratio"] = int(saved_settings.get("etf_target_ratio", 50))
        st.session_state["saved_quality_tilt"] = int(saved_settings.get("quality_tilt", 60))
        st.session_state["saved_use_learned"] = bool(saved_settings.get("use_learned_formula", True))
        st.session_state["portfolio_editor_ver"] = 0
        st.session_state["portfolio_loaded"] = True

    ver = st.session_state["portfolio_editor_ver"]

    # 저장소 상태 안내 + 백업/복원
    storage_col1, storage_col2 = st.columns([3, 1])
    db_kind, pg_err = get_db_status()
    if db_kind == "postgres":
        storage_col1.success("🗄️ **영구 저장 DB(PostgreSQL) 연결됨** — 종목·수량·평단가·공식 설정이 자동 저장되며 페이지 업데이트 후에도 유지됩니다.")
    elif pg_err:
        storage_col1.warning(
            f"⚠️ **PostgreSQL 연결 실패로 SQLite 폴백 모드 동작 중** (`{pg_err}`)\n\n"
            "Streamlit Cloud에서 Supabase 사용 시 Direct(`db.*.supabase.co:5432`)는 IPv6 전용이라 연결이 차단될 수 있습니다. "
            "Supabase 대시보드에서 **Session/Transaction Pooler URL (`aws-0-...pooler.supabase.com:6543` 또는 `5432`)**을 Secrets의 `DATABASE_URL`에 입력해 주세요."
        )
        if storage_col1.button("🔄 PostgreSQL 재연결 시도"):
            reset_pg_check()
            init_db()
            st.rerun()
    else:
        storage_col1.info("💾 **로컬 DB(SQLite) 자동 저장 활성** — 새로고침 시 유지됩니다. (Streamlit Cloud 재배포 시에도 영구 보존하려면 Secrets에 `DATABASE_URL`을 설정하세요.)")

    with storage_col2.expander("📤 백업 / 📥 복원"):
        export_payload = {
            "watchlist": st.session_state["saved_watchlist"],
            "holdings": st.session_state["saved_holdings"],
            "extra_cash": st.session_state["saved_extra_cash"],
            "etf_target_ratio": st.session_state["saved_etf_ratio"],
            "quality_tilt": st.session_state["saved_quality_tilt"],
            "use_learned_formula": st.session_state["saved_use_learned"],
        }
        st.download_button(
            "📥 JSON 백업",
            data=json.dumps(export_payload, ensure_ascii=False, indent=2),
            file_name="my_portfolio_backup.json",
            mime="application/json",
            use_container_width=True,
        )
        uploaded_json = st.file_uploader("JSON 불러오기", type=["json"], label_visibility="collapsed")
        if uploaded_json is not None:
            try:
                imp = json.load(uploaded_json)
                imp_wl = [t for t in imp.get("watchlist", []) if t in all_universe_tickers]
                st.session_state["saved_watchlist"] = imp_wl or default_tickers
                st.session_state["saved_holdings"] = imp.get("holdings", {})
                st.session_state["saved_extra_cash"] = float(imp.get("extra_cash", 2000.0))
                st.session_state["saved_etf_ratio"] = int(imp.get("etf_target_ratio", 50))
                st.session_state["saved_quality_tilt"] = int(imp.get("quality_tilt", 60))
                st.session_state["saved_use_learned"] = bool(imp.get("use_learned_formula", True))
                save_portfolio_holdings(st.session_state["saved_holdings"], "default")
                save_portfolio_settings({
                    "watchlist": st.session_state["saved_watchlist"],
                    "extra_cash": st.session_state["saved_extra_cash"],
                    "etf_target_ratio": st.session_state["saved_etf_ratio"],
                    "quality_tilt": st.session_state["saved_quality_tilt"],
                    "use_learned_formula": st.session_state["saved_use_learned"],
                }, "default")
                st.session_state["portfolio_editor_ver"] += 1
                st.success("복원 완료!")
                st.rerun()
            except Exception as imp_e:
                st.error(f"복원 오류: {imp_e}")

    selected_watchlist = st.multiselect(
        "보유 중이거나 편입할 종목 티커를 선택하세요 (S&P 500 + ETF 선택 가능):",
        options=all_universe_tickers,
        default=[t for t in st.session_state["saved_watchlist"] if t in all_universe_tickers],
        key=f"wl_select_{ver}",
    )

    if selected_watchlist != st.session_state["saved_watchlist"]:
        st.session_state["saved_watchlist"] = list(selected_watchlist)
        save_portfolio_settings({
            "watchlist": st.session_state["saved_watchlist"],
            "extra_cash": st.session_state["saved_extra_cash"],
            "etf_target_ratio": st.session_state["saved_etf_ratio"],
            "quality_tilt": st.session_state["saved_quality_tilt"],
            "use_learned_formula": st.session_state["saved_use_learned"],
        }, "default")

    if selected_watchlist:
        missing_tickers = [t for t in selected_watchlist if t not in analyzed_tickers]

        if missing_tickers:
            st.warning(f"⚠️ 선택한 종목 중 아직 AI 적정가 분석이 안 된 종목이 있습니다: **{', '.join(missing_tickers)}**")
            if st.button(f"⚡ 미분석 {len(missing_tickers)}개 종목 즉시 AI 분석 실행하기", type="primary"):
                with st.spinner(f"{', '.join(missing_tickers)} AI 분석 진행 중..."):
                    run_ai_pipeline_once(limit=len(missing_tickers), specific_tickers=missing_tickers)
                    st.success("✅ 분석 완료! 리밸런싱 표를 불러옵니다.")
                    st.rerun()

        ready_tickers = [t for t in selected_watchlist if t in analyzed_tickers]
        if ready_tickers:
            needed_cols = ["ticker", "company", "sector", "close_price", "base_target", "upside_pct", "score", "gaap_opm", "oe_yield", "fcf_yield", "net_debt_ebitda"]
            base_watch = df[df["ticker"].isin(ready_tickers)][
                [c for c in needed_cols if c in df.columns]
            ].copy()

            # saved_holdings 순서 및 값 유지 (신규 편입 종목만 기본값 초기화)
            saved_holdings = st.session_state["saved_holdings"]
            init_shares = []
            init_avg_prices = []
            new_holdings_added = False
            for _, bw_row in base_watch.iterrows():
                tk = str(bw_row["ticker"])
                cur_p = round(float(bw_row["close_price"]), 2)
                if tk in saved_holdings:
                    init_shares.append(float(saved_holdings[tk].get("shares", 10.0)))
                    init_avg_prices.append(float(saved_holdings[tk].get("avg_price", cur_p)))
                else:
                    init_shares.append(10.0)
                    init_avg_prices.append(cur_p)
                    saved_holdings[tk] = {"shares": 10.0, "avg_price": cur_p}
                    new_holdings_added = True

            if new_holdings_added:
                st.session_state["saved_holdings"] = saved_holdings
                save_portfolio_holdings(saved_holdings, "default")

            input_df = pd.DataFrame({
                "티커": base_watch["ticker"].values,
                "종목명": base_watch["company"].values,
                "현재가($)": base_watch["close_price"].astype(float).round(2).values,
                "보유수량(주)": init_shares,
                "내_평단가($)": init_avg_prices,
            })

            editor_key = f"portfolio_editor_{ver}_{'_'.join(base_watch['ticker'].tolist())}"
            edited_df = st.data_editor(
                input_df,
                column_config={
                    "티커": st.column_config.TextColumn(disabled=True),
                    "종목명": st.column_config.TextColumn(disabled=True),
                    "현재가($)": st.column_config.NumberColumn(disabled=True, format="$%.2f"),
                    "보유수량(주)": st.column_config.NumberColumn(min_value=0.0, step=1.0, format="%.2f"),
                    "내_평단가($)": st.column_config.NumberColumn(min_value=0.0, step=0.5, format="$%.2f"),
                },
                use_container_width=True,
                hide_index=True,
                key=editor_key,
            )

            # 표 수정 시 즉시 DB 자동 저장
            holdings_changed = False
            for _, erow in edited_df.iterrows():
                tk = str(erow["티커"])
                sh = round(float(erow["보유수량(주)"] or 0.0), 4)
                ap = round(float(erow["내_평단가($)"] or 0.0), 4)
                prev = st.session_state["saved_holdings"].get(tk, {})
                if abs(prev.get("shares", -1.0) - sh) > 1e-6 or abs(prev.get("avg_price", -1.0) - ap) > 1e-6:
                    st.session_state["saved_holdings"][tk] = {"shares": sh, "avg_price": ap}
                    holdings_changed = True

            if holdings_changed:
                save_portfolio_holdings(st.session_state["saved_holdings"], "default")

            extra_cash = st.number_input(
                "추가 투입할 현금 (USD $, 기존 보유분만으로 비중 조절 시 0 입력):",
                min_value=0.0,
                max_value=10000000.0,
                value=float(st.session_state["saved_extra_cash"]),
                step=500.0,
                key=f"cash_input_{ver}",
            )

            merge_cols = [c for c in ["ticker", "sector", "base_target", "upside_pct", "score", "gaap_opm", "oe_yield", "fcf_yield", "net_debt_ebitda"] if c in base_watch.columns]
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

            # DB에서 AI가 학습한 최신 전역 공식 계수 로드
            learned_w = load_learned_weights()

            # 코어(ETF) vs 위성(개별주) & 10년 지속가능 ROE(퀄리티) 성향 슬라이더 (1회만 생성)
            has_etf = (reb_df["sector"] == "Index / ETF").any() if "sector" in reb_df.columns else False
            has_stock = (reb_df["sector"] != "Index / ETF").any() if "sector" in reb_df.columns else True

            col_s1, col_s2 = st.columns(2)
            if has_etf and has_stock:
                etf_target_ratio = col_s1.slider(
                    "🛡️ 코어(지수 ETF) 목표 비중 (%):",
                    0, 100, int(st.session_state["saved_etf_ratio"]), 5,
                    key=f"etf_slider_{ver}",
                )
            elif has_etf:
                etf_target_ratio = 100
            else:
                etf_target_ratio = 0

            quality_tilt = col_s2.slider(
                "💎 개별주 성향 (0=안전마진 중심 ↔ 100=10년 지속ROE·퀄리티 중심):",
                0, 100, int(st.session_state["saved_quality_tilt"]), 10,
                key=f"qual_slider_{ver}",
            ) if has_stock else 50

            # 학습 공식 적용 토글 & 미학습 종목 일괄 학습 버튼
            f_col1, f_col2 = st.columns([2, 1])
            use_learned = f_col1.toggle(
                "🧠 개별주 차트 상관관계 학습 공식 적용 (과거 주가와 Merit 상관관계가 개선된 종목별 맞춤 가중치 사용)",
                value=bool(st.session_state["saved_use_learned"]),
                key=f"use_learned_{ver}",
            )

            non_etf_tickers = reb_df.loc[reb_df["sector"] != "Index / ETF", "티커"].tolist() if "sector" in reb_df.columns else []
            unlearned_stocks = [t for t in non_etf_tickers if t not in learned_formulas and "." not in t]
            if unlearned_stocks:
                if f_col2.button(f"🧠 미학습 {len(unlearned_stocks)}개 종목 차트 학습", use_container_width=True):
                    prog_l = st.progress(0)
                    ok_cnt = 0
                    for idx_l, t_learn in enumerate(unlearned_stocks, start=1):
                        res_l = learn_stock_formula(t_learn, quality_tilt=quality_tilt)
                        if "error" not in res_l:
                            save_learned_formula(t_learn, res_l)
                            ok_cnt += 1
                        prog_l.progress(idx_l / len(unlearned_stocks))
                    st.success(f"{ok_cnt}개 종목 과거 차트 상관관계 학습 완료!")
                    st.rerun()

            # 설정 변경 시 DB 저장
            settings_changed = (
                abs(st.session_state["saved_extra_cash"] - float(extra_cash)) > 1e-6
                or (has_etf and has_stock and st.session_state["saved_etf_ratio"] != int(etf_target_ratio))
                or (has_stock and st.session_state["saved_quality_tilt"] != int(quality_tilt))
                or st.session_state["saved_use_learned"] != bool(use_learned)
            )
            if settings_changed:
                st.session_state["saved_extra_cash"] = float(extra_cash)
                if has_etf and has_stock:
                    st.session_state["saved_etf_ratio"] = int(etf_target_ratio)
                if has_stock:
                    st.session_state["saved_quality_tilt"] = int(quality_tilt)
                st.session_state["saved_use_learned"] = bool(use_learned)
                save_portfolio_settings({
                    "watchlist": st.session_state["saved_watchlist"],
                    "extra_cash": st.session_state["saved_extra_cash"],
                    "etf_target_ratio": st.session_state["saved_etf_ratio"],
                    "quality_tilt": st.session_state["saved_quality_tilt"],
                    "use_learned_formula": st.session_state["saved_use_learned"],
                }, "default")

            # 목표 비중 산출 (전역 학습 계수 learned_w + 종목별 차트 학습 공식 통합 적용)
            stock_target_ratio = 100 - etf_target_ratio
            is_etf = (reb_df["sector"] == "Index / ETF") if "sector" in reb_df.columns else pd.Series([False] * len(reb_df))
            reb_df["AI목표비중(%)"] = 0.0
            reb_df["추정지속ROE(%)"] = 0.0
            reb_df["적용공식"] = "ETF 코어"
            reb_df["차트상관계수(r)"] = np.nan

            if is_etf.any() and etf_target_ratio > 0:
                reb_df.loc[is_etf, "AI목표비중(%)"] = round(etf_target_ratio / is_etf.sum(), 2)

            if (~is_etf).any() and stock_target_ratio > 0:
                sub = reb_df.loc[~is_etf].copy()
                opm_part = sub["gaap_opm"].fillna(15.0).clip(lower=0.0, upper=50.0) * learned_w["opm_w"] if "gaap_opm" in sub.columns else 10.0
                oe_part = sub["oe_yield"].fillna(4.0).clip(lower=0.0, upper=15.0) * learned_w["oe_w"] if "oe_yield" in sub.columns else 5.0
                est_roe = (opm_part + oe_part).clip(upper=35.0)

                if "net_debt_ebitda" in sub.columns:
                    est_roe = est_roe.where(~(sub["net_debt_ebitda"].fillna(0) > 2.5), est_roe * learned_w["debt_pen"])

                val_score = sub["upside_pct"].clip(lower=2.0)
                qual_score = est_roe * ((sub["score"] / 100.0) ** 2) * 1.5
                w_q = quality_tilt / 100.0
                baseline_hybrid_w = ((sub["score"] / 100.0) ** learned_w["alpha"]) * ((1 - w_q) * val_score + w_q * qual_score)

                final_merits = []
                formula_labels = []
                corr_values = []
                for idx_s, srow in sub.iterrows():
                    tk = str(srow["티커"])
                    if use_learned and tk in learned_formulas:
                        l_meta = learned_formulas[tk]
                        m_val = score_stock_with_learned_formula(srow, l_meta, quality_tilt=quality_tilt)
                        final_merits.append(m_val)
                        formula_labels.append("🧠 차트학습공식")
                        corr_values.append(l_meta.get("learned_corr"))
                    else:
                        final_merits.append(float(baseline_hybrid_w.loc[idx_s]))
                        formula_labels.append(f"전역공식(α={learned_w['alpha']})")
                        corr_values.append(np.nan)

                merit_series = pd.Series(final_merits, index=sub.index).clip(lower=1.0)
                reb_df.loc[~is_etf, "추정지속ROE(%)"] = est_roe.round(1)
                reb_df.loc[~is_etf, "AI목표비중(%)"] = (merit_series / merit_series.sum() * stock_target_ratio).round(2)
                reb_df.loc[~is_etf, "적용공식"] = formula_labels
                reb_df.loc[~is_etf, "차트상관계수(r)"] = corr_values

            reb_df["목표평가액($)"] = (total_portfolio_value * reb_df["AI목표비중(%)"] / 100).round(2)
            reb_df["조정금액($)"] = (reb_df["목표평가액($)"] - reb_df["현재평가액($)"]).round(2)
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
                "티커", "적용공식", "차트상관계수(r)", "현재평가액($)", "현재수익률(%)", "현재비중(%)",
                "AI목표비중(%)", "조정금액($)", "주문수량(주)", "추정지속ROE(%)", "score", "upside_pct"
            ]
            existing_result_cols = [c for c in result_cols if c in reb_df.columns]
            st.dataframe(
                reb_df[existing_result_cols].sort_values(by="AI목표비중(%)", ascending=False),
                use_container_width=True,
                hide_index=True
            )
            # 📄 포트폴리오 통합 PDF 다운로드 & 📲 텔레그램 PDF 즉시 전송
            port_pdf_bytes = generate_portfolio_report_pdf(
             reb_df=reb_df,
             total_stock_value=float(total_stock_value),
             total_portfolio_value=float(total_portfolio_value),
             extra_cash=float(extra_cash),
             weighted_upside=float(weighted_upside),
             etf_ratio=int(etf_target_ratio),
             quality_tilt=int(quality_tilt),
            )
            pdf_c1, pdf_c2 = st.columns(2)
            pdf_c1.download_button(
             label="📄 포트폴리오 리밸런싱 주문서 PDF 다운로드",
             data=port_pdf_bytes,
             file_name="AI_Portfolio_Rebalancing_Report.pdf",
             mime="application/pdf",
             use_container_width=True,
            )

            if pdf_c2.button("📲 내 텔레그램으로 이 PDF 리포트 바로 보내기", use_container_width=True):
                with st.spinner("텔레그램으로 포트폴리오 PDF 전송 중..."):
                    raw_token = os.getenv("TELEGRAM_BOT_TOKEN") or st.secrets.get("TELEGRAM_BOT_TOKEN", "")
                    raw_cid = os.getenv("TELEGRAM_CHAT_ID") or st.secrets.get("TELEGRAM_CHAT_ID", "")
                    tg_token = str(raw_token).strip().strip('"').strip("'")
                    tg_chat_id = str(raw_cid).strip().strip('"').strip("'")

                ok_pdf, msg_pdf = send_telegram_pdf(
                     pdf_bytes=port_pdf_bytes,
                     filename="AI_Portfolio_Rebalancing_Report.pdf",
                     caption=f"📊 AI 포트폴리오 리밸런싱 실행서 (총 운용자산: ${total_portfolio_value:,.0f} | 기대수익률: {weighted_upside:+.2f}%)",
                     bot_token=tg_token,
                     chat_id=tg_chat_id,
                 )
                if ok_pdf:
                    st.success("✅ 스마트폰 텔레그램으로 PDF 리포트가 발송되었습니다!")
                else:
                    st.error(f"❌ 발송 실패: {msg_pdf}")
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

                            max_sec = sector_alloc.sort_values(by="AI목표비중(%)", ascending=False).iloc[0]
                            if max_sec["sector"] != "Index / ETF" and max_sec["AI목표비중(%)"] > 50:
                                st.warning(f"⚠️ **섹터 쏠림 주의:** 개별 섹터(**{max_sec['sector']}**) 비중이 **{max_sec['AI목표비중(%)']:.1f}%**로 과도하게 집중되어 있습니다.")

            st.markdown("---")
            st.subheader("🧠 AI 공식 자가 학습 & 계수 자동 진화 엔진")
            st.caption(f"현재 적용 계수: α={learned_w['alpha']} | OPM가중={learned_w['opm_w']} | OE가중={learned_w['oe_w']} | 부채보정={learned_w['debt_pen']} (업데이트: {learned_w['updated_at']})")

            if st.button("🔄 누적 DB 데이터로 공식 계수 재학습 실행", use_container_width=True):
                with st.spinner("과거 예측 기록과 현재 주가를 대조해 최적 계수를 학습 중입니다..."):
                    opt_res = run_self_learning_optimization(min_samples=3)
                    if opt_res["status"] == "error":
                        st.warning(opt_res["message"])
                    else:
                        w = opt_res["weights"]
                        st.success(
                            f"✅ 학습 완료! (샘플 {w['sample_size']}건) | "
                            f"가중 적중률: {w['hit_rate_before']}% → **{w['hit_rate_after']}%** | "
                            f"가중 수익률: {w['ret_before']:+.2f}% → **{w['ret_after']:+.2f}%**"
                        )
                        st.rerun()

with tab4:
    st.subheader("🧠 개별주 과거 차트 상관관계 기반 공식 학습 · 개선")
    st.caption(
        "기존의 임의 공식(GAAP OPM×0.65 + OE Yield×1.2 등)을 각 개별주의 과거 실제 SEC 공시 재무와 주가 차트에 적용해 보고, "
        "Merit 점수가 실제 주가 차트 변동과 더 높은 상관관계(Correlation)를 갖도록 종목별 최적 가중치를 학습합니다."
    )

    stock_candidates = universe_df[
        (universe_df["sector"] != "Index / ETF") & (~universe_df["ticker"].str.contains(r"\.", regex=True, na=False))
    ].copy()
    learn_tickers = sorted(stock_candidates["ticker"].dropna().unique().tolist())

    if not learn_tickers:
        st.warning("학습 가능한 미국 개별 종목 유니버스가 없습니다.")
    else:
        default_learn_tk = target_ticker if target_ticker in learn_tickers else ("NFLX" if "NFLX" in learn_tickers else learn_tickers[0])
        lc1, lc2, lc3, lc4 = st.columns([2, 1, 1, 1])
        learn_ticker = lc1.selectbox(
            "학습할 개별 종목 선택",
            options=learn_tickers,
            index=learn_tickers.index(default_learn_tk),
            key="learn_ticker_select",
        )
        lookback_years = lc2.selectbox("과거 학습 기간", [3, 4, 5], index=1, format_func=lambda y: f"최근 {y}년")
        horizon_label = lc3.selectbox("차트 검증 간격(H)", ["3개월 (90일)", "6개월 (180일)", "1년 (365일)"], index=0)
        horizon_map = {"3개월 (90일)": 90, "6개월 (180일)": 180, "1년 (365일)": 365}
        horizon_days = horizon_map[horizon_label]

        obj_label = lc4.selectbox(
            "상관관계 학습 목표",
            ["혼합 (예측+추세)", "향후 수익률 예측", "차트 추세 동행"],
            index=0,
        )
        obj_map = {
            "혼합 (예측+추세)": "hybrid",
            "향후 수익률 예측": "forward_return",
            "차트 추세 동행": "chart_trend",
        }
        objective = obj_map[obj_label]

        opt_c1, opt_c2, opt_c3 = st.columns([1.5, 1.5, 1.5])
        reg_label = opt_c1.selectbox(
            "기존 공식 보존 강도 (과적합 방지)",
            ["약함 (데이터 중심)", "보통 (균형 개선)", "강함 (기존 공식 미세보정)"],
            index=1,
        )
        reg_map = {"약함 (데이터 중심)": 0.05, "보통 (균형 개선)": 0.15, "강함 (기존 공식 미세보정)": 0.40}
        reg_strength = reg_map[reg_label]

        enforce_non_neg = opt_c2.checkbox(
            "경제적 방향 제약 (수익성·성장·저평가 ≥ 0)",
            value=True,
            help="체크하면 우량 지표에 음의 가중치가 붙는 과적합을 방지합니다.",
        )

        btn_c1, btn_c2 = st.columns(2)
        if btn_c1.button(f"🚀 '{learn_ticker}' 과거 차트 상관관계 학습 & 저장", type="primary", use_container_width=True):
            with st.spinner(f"{learn_ticker}의 SEC EDGAR 과거 공시 & 주가 차트 결합 학습 중..."):
                l_res = learn_stock_formula(
                    ticker=learn_ticker,
                    lookback_years=lookback_years,
                    horizon_days=horizon_days,
                    objective=objective,
                    reg_strength=reg_strength,
                    quality_tilt=int(st.session_state.get("saved_quality_tilt", 60)),
                    enforce_non_negative=enforce_non_neg,
                )
                if "error" in l_res:
                    st.error(l_res["error"])
                else:
                    save_learned_formula(learn_ticker, l_res)
                    st.session_state["last_learn_result"] = l_res
                    st.success(
                        f"✅ {learn_ticker} 학습 완료! 상관계수 {l_res['baseline_corr']:+.3f} → {l_res['learned_corr']:+.3f} "
                        "(DB 저장 완료, 3번 탭 포트폴리오 시뮬레이터에 즉시 반영됩니다)"
                    )

        port_stock_list = [
            t for t in st.session_state.get("saved_watchlist", [])
            if t in learn_tickers
        ]
        if btn_c2.button(
            f"⚡ 내 포트폴리오 개별주 ({len(port_stock_list)}개) 일괄 차트 학습",
            use_container_width=True,
            disabled=(len(port_stock_list) == 0),
        ):
            prog_batch = st.progress(0)
            batch_logs = []
            for idx_b, tk_b in enumerate(port_stock_list, start=1):
                res_b = learn_stock_formula(
                    ticker=tk_b,
                    lookback_years=lookback_years,
                    horizon_days=horizon_days,
                    objective=objective,
                    reg_strength=reg_strength,
                    quality_tilt=int(st.session_state.get("saved_quality_tilt", 60)),
                    enforce_non_negative=enforce_non_neg,
                )
                if "error" not in res_b:
                    save_learned_formula(tk_b, res_b)
                    st.session_state["last_learn_result"] = res_b
                    batch_logs.append(f"{tk_b}: {res_b['baseline_corr']:+.2f}→{res_b['learned_corr']:+.2f}")
                else:
                    batch_logs.append(f"{tk_b}: 실패({res_b['error']})")
                prog_batch.progress(idx_b / len(port_stock_list))
            st.success("일괄 학습 결과: " + " | ".join(batch_logs))

        last_res = st.session_state.get("last_learn_result")
        if last_res and "error" not in last_res:
            st.markdown("---")
            st.markdown(f"#### 📊 **{last_res['ticker']}** 학습 결과 리포트 (유효 검증 샘플: {last_res['sample_count']}개월, H={last_res['horizon_days']}일)")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("기존 임의 공식 상관계수 (r)", f"{last_res['baseline_corr']:+.3f}")
            k2.metric(
                "개선 학습 공식 상관계수 (r)",
                f"{last_res['learned_corr']:+.3f}",
                delta=f"{last_res['learned_corr'] - last_res['baseline_corr']:+.3f}",
            )
            k3.metric(
                "순위 상관계수 (Spearman ρ)",
                f"{last_res['learned_spearman']:+.3f}",
                delta=f"기존 {last_res['baseline_spearman']:+.3f} 대비 {last_res['learned_spearman'] - last_res['baseline_spearman']:+.3f}",
            )
            oos_txt = (
                f"{last_res['oos_learned_corr']:+.3f} (기존 {last_res['oos_baseline_corr']:+.3f})"
                if last_res.get("oos_learned_corr") is not None
                else "샘플 부족"
            )
            k4.metric(
                "Merit 상위구간 상승 적중률",
                f"{last_res['hit_rate']:.1f}%",
                delta=f"상위 평균 {last_res['high_avg_ret']:+.1f}% vs 하위 {last_res['low_avg_ret']:+.1f}%",
            )
            st.caption(
                f"🔍 **최근 35% Out-of-Sample 검증 상관계수:** {oos_txt} | "
                f"**순수 미래({last_res['horizon_days']}일) 수익률 예측 r:** 기존 `{last_res['fwd_base_corr']:+.3f}` → 개선 `{last_res['fwd_learn_corr']:+.3f}`"
            )

            # 시계열 차트: 실제 주가 vs 기존 Merit vs 학습된 Merit (표준화 비교 + 실제 주가)
            panel_df = last_res["panel"].copy()
            for col_name, z_col in [("baseline_merit", "base_z"), ("learned_merit", "learn_z")]:
                std_v = panel_df[col_name].std()
                panel_df[z_col] = (panel_df[col_name] - panel_df[col_name].mean()) / std_v if std_v > 1e-9 else 0.0

            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Scatter(
                x=panel_df["date"],
                y=panel_df["price"],
                name="실제 주가 ($)",
                line=dict(color="#111827", width=3),
            ))
            fig_cmp.add_trace(go.Scatter(
                x=panel_df["date"],
                y=panel_df["base_z"],
                name=f"기존 임의 공식 Merit (r={last_res['baseline_corr']:+.2f})",
                yaxis="y2",
                line=dict(color="#9CA3AF", width=2, dash="dot"),
            ))
            fig_cmp.add_trace(go.Scatter(
                x=panel_df["date"],
                y=panel_df["learn_z"],
                name=f"개선 학습 공식 Merit (r={last_res['learned_corr']:+.2f})",
                yaxis="y2",
                line=dict(color="#2563EB", width=3),
            ))
            fig_cmp.update_layout(
                title=f"{last_res['ticker']} 실제 주가 차트 vs 공식 Merit 추이 비교",
                yaxis=dict(title="실제 주가 ($)"),
                yaxis2=dict(title="표준화 Merit (Z-Score)", overlaying="y", side="right"),
                hovermode="x unified",
                height=420,
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

            # 지표별 상관관계 및 가중치 변화
            detail_rows = []
            for fk in FEATURE_KEYS:
                detail_rows.append({
                    "재무·밸류에이션 지표": FEATURE_LABELS[fk],
                    "실제 차트 상관계수(r)": last_res["factor_corrs"].get(fk, 0.0),
                    "기존 가중치": last_res["baseline_weights"].get(fk, 0.0),
                    "학습 개선 가중치": last_res["weights"].get(fk, 0.0),
                })
            detail_df = pd.DataFrame(detail_rows)

            dc1, dc2 = st.columns([1.2, 1])
            with dc1:
                st.markdown("##### 📐 공식 가중치 변화 (Before → After)")
                st.dataframe(detail_df, use_container_width=True, hide_index=True)
            with dc2:
                fig_bar = px.bar(
                    detail_df,
                    x="실제 차트 상관계수(r)",
                    y="재무·밸류에이션 지표",
                    orientation="h",
                    title="개별 지표별 실제 차트 상관계수(r)",
                    color="실제 차트 상관계수(r)",
                    color_continuous_scale="RdBu",
                    range_color=[-0.8, 0.8],
                )
                fig_bar.update_layout(height=320, yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig_bar, use_container_width=True)

        # DB에 저장된 전체 종목 학습 현황
        all_saved_formulas = load_all_learned_formulas()
        if all_saved_formulas:
            st.markdown("---")
            st.markdown("#### 💾 DB에 저장된 종목별 학습 공식 목록")
            saved_rows = []
            for tk, meta in sorted(all_saved_formulas.items()):
                saved_rows.append({
                    "티커": tk,
                    "기존 r": meta.get("baseline_corr"),
                    "개선 r": meta.get("learned_corr"),
                    "개선폭": round((meta.get("learned_corr") or 0) - (meta.get("baseline_corr") or 0), 3),
                    "OOS 검증 r": meta.get("oos_learned_corr"),
                    "적중률(%)": meta.get("hit_rate"),
                    "샘플(개월)": meta.get("sample_count"),
                    "학습목표": meta.get("objective"),
                    "업데이트 시각": meta.get("updated_at"),
                })
            st.dataframe(pd.DataFrame(saved_rows), use_container_width=True, hide_index=True)

            del_col1, del_col2 = st.columns([2, 1])
            del_tk = del_col1.selectbox("학습 공식 초기화할 티커 선택", options=sorted(all_saved_formulas.keys()), key="del_formula_tk")
            if del_col2.button("🗑️ 선택 종목 기본 공식으로 되돌리기", use_container_width=True):
                delete_learned_formula(del_tk)
                st.success(f"{del_tk} 학습 공식을 삭제하고 기본 공식으로 복원했습니다.")
                st.rerun()